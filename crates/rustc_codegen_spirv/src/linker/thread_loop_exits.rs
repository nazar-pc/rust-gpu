//! Turn loop iterations which provably end the loop into direct branches to the loop's merge block.
//!
//! Rust `for` loops go through `Option`: `Iterator::next()` picks `Some`/`None`, then `match` checks
//! which of them it was. Structurization on top of that only leaves loops from the back-edge, with
//! everything else expressed as (nested) selections, so all loops end up looking like this:
//! ```text
//! loop {
//!     let next = if i < n { (1, i) } else { (0, undef) };
//!     if next.0 != 0 { body(next.1) }
//!     if !(next.0 != 0) { break }
//! }
//! ```
//!
//! Drivers don't see through that, which prevents them from finding induction variables and trip
//! counts, and leaves the conditions to be computed several times at runtime. This pass produces the
//! loop one would have written by hand:
//! ```text
//! loop {
//!     if !(i < n) { break }
//!     body(i)
//! }
//! ```
//!
//! This is a special case of jump threading. For every unconditional branch inside of a loop, the
//! path following it is evaluated using values which are known when arriving from that specific
//! block. When such path has no side effects and ends up in the loop's merge block, branch goes there
//! directly. Leaving a loop from arbitrarily nested selections is allowed by structured control-flow
//! rules, hence there is no need to duplicate or restructure anything.

use super::simple_passes::outgoing_edges;
use rspirv::dr::{Block, Function, Instruction, Module, ModuleHeader, Operand};
use rspirv::spirv::{Op, Word};
use rustc_data_structures::fx::{FxHashMap, FxHashSet};

/// Limit for the number of definitions looked at when evaluating a condition.
const MAX_EVAL_STEPS: usize = 256;

/// Returns the number of threaded edges.
pub fn thread_loop_exits(module: &mut Module) -> usize {
    let header = module.header.as_mut().unwrap();
    let globals = module
        .types_global_values
        .iter()
        .filter_map(|inst| Some((inst.result_id?, inst.clone())))
        .collect::<FxHashMap<_, _>>();

    module
        .functions
        .iter_mut()
        .map(|func| thread_loop_exits_in_function(header, &globals, func))
        .sum()
}

fn thread_loop_exits_in_function(
    header: &mut ModuleHeader,
    globals: &FxHashMap<Word, Instruction>,
    func: &mut Function,
) -> usize {
    let mut threaded = 0;
    // Structured control-flow implies that outer loops come before the ones nested in them, visiting
    // inner loops first means values leaving several loops at once are handled correctly
    for header_idx in (0..func.blocks.len()).rev() {
        let Some(loop_) = Loop::find(func, header_idx) else {
            continue;
        };
        let exits = find_exits(globals, func, &loop_);
        if exits.is_empty() || !close_over_loop_values(header, globals, func, &loop_) {
            continue;
        }
        // Every threaded edge changes `OpPhi`s and predecessors, hence paths are not reused
        for exit_block in exits {
            threaded += usize::from(thread_exit(header, globals, func, &loop_, exit_block));
        }
    }
    threaded
}

struct Loop {
    merge: Word,
    /// Labels of all blocks that belong to the loop, including nested loops
    body: FxHashSet<Word>,
    /// Labels of the blocks directly in this loop which can branch to the merge block
    can_exit: Vec<Word>,
}

impl Loop {
    fn find(func: &Function, header_idx: usize) -> Option<Self> {
        let header_block = &func.blocks[header_idx];
        let (merge, continue_target) = loop_merge(header_block)?;
        let blocks = blocks_by_label(func);
        let header = header_block.label_id().unwrap();

        let reachable = |from: Word, stop: &[Word]| {
            let mut visited = FxHashSet::default();
            let mut queue = vec![from];
            while let Some(label) = queue.pop() {
                if !stop.contains(&label) && visited.insert(label) {
                    queue.extend(outgoing_edges(blocks[&label]));
                }
            }
            visited
        };

        let body = reachable(header, &[merge]);
        // Only the back-edge block is allowed to leave the loop from the continue construct
        let mut excluded = reachable(continue_target, &[header, merge]);
        for block in &func.blocks {
            let label = block.label_id().unwrap();
            if label == header || !body.contains(&label) {
                continue;
            }
            if let Some((nested_merge, _)) = loop_merge(block) {
                excluded.extend(reachable(label, &[nested_merge]));
            }
            // HACK leaving a loop from a nested `OpSwitch` is allowed, but `naga` turns it into
            // `Statement::Break`, which only leaves the innermost loop *or* switch
            if let [.., merge_inst, terminator] = &block.instructions[..]
                && merge_inst.class.opcode == Op::SelectionMerge
                && terminator.class.opcode == Op::Switch
            {
                let switch_merge = merge_inst.operands[0].unwrap_id_ref();
                for target in outgoing_edges(block) {
                    excluded.extend(reachable(target, &[switch_merge, continue_target, merge]));
                }
            }
        }
        let can_exit = func
            .blocks
            .iter()
            .map(|block| block.label_id().unwrap())
            .filter(|label| body.contains(label) && !excluded.contains(label))
            .collect();

        Some(Self {
            merge,
            body,
            can_exit,
        })
    }
}

fn loop_merge(block: &Block) -> Option<(Word, Word)> {
    let merge_inst = block.instructions.iter().rev().nth(1)?;
    (merge_inst.class.opcode == Op::LoopMerge).then(|| {
        (
            merge_inst.operands[0].unwrap_id_ref(),
            merge_inst.operands[1].unwrap_id_ref(),
        )
    })
}

fn blocks_by_label(func: &Function) -> FxHashMap<Word, &Block> {
    func.blocks
        .iter()
        .map(|block| (block.label_id().unwrap(), block))
        .collect()
}

fn predecessors(func: &Function) -> FxHashMap<Word, Vec<Word>> {
    let mut predecessors = FxHashMap::<_, Vec<_>>::default();
    for block in &func.blocks {
        let label = block.label_id().unwrap();
        for target in outgoing_edges(block) {
            let preds = predecessors.entry(target).or_default();
            if !preds.contains(&label) {
                preds.push(label);
            }
        }
    }
    predecessors
}

/// A side-effect-free path that starts at a specific edge and ends with leaving the loop.
struct ExitPath<'a> {
    globals: &'a FxHashMap<Word, Instruction>,
    /// Definitions in the function together with labels of blocks they are in
    defs: &'a FxHashMap<Word, (Word, &'a Instruction)>,
    /// Labels of the blocks on the path
    visited: FxHashSet<Word>,
    /// `OpPhi`s on the path and what they are for this specific path
    phis: FxHashMap<Word, Word>,
    /// Conditions known from branches that lead to the start of the path
    facts: FxHashMap<Word, bool>,
}

impl ExitPath<'_> {
    /// Follow the edge `from -> to` until reaching the merge block of the loop.
    fn follow(
        &mut self,
        blocks: &FxHashMap<Word, &Block>,
        merge: Word,
        mut from: Word,
        mut to: Word,
    ) -> Option<Word> {
        while to != merge {
            let block = blocks[&to];
            if loop_merge(block).is_some() || !self.visited.insert(to) {
                return None;
            }

            // `OpPhi`s in the same block can't observe each other
            let mut phis = Vec::new();
            let (terminator, instructions) = block.instructions.split_last().unwrap();
            for inst in instructions {
                match inst.class.opcode {
                    Op::Phi => {
                        let value = phi_value(inst, from)?;
                        let value = self.phis.get(&value).copied().unwrap_or(value);
                        phis.push((inst.result_id.unwrap(), value));
                    }
                    Op::Load if inst.operands.len() == 1 => {}
                    Op::Line | Op::NoLine | Op::SelectionMerge => {}
                    opcode if is_pure(opcode) => {}
                    _ => return None,
                }
            }
            self.phis.extend(phis);

            from = to;
            to = match terminator.class.opcode {
                Op::Branch => terminator.operands[0].unwrap_id_ref(),
                Op::BranchConditional => {
                    let condition = terminator.operands[0].unwrap_id_ref();
                    let condition = self.eval(condition, &[], &mut { MAX_EVAL_STEPS })?;
                    terminator.operands[if condition != 0 { 1 } else { 2 }].unwrap_id_ref()
                }
                _ => return None,
            };
        }
        Some(from)
    }

    /// Evaluate a boolean or a 32-bit integer nested in the value `id` at `indices`.
    fn eval(&self, id: Word, indices: &[u32], steps: &mut usize) -> Option<u32> {
        *steps = steps.checked_sub(1)?;
        if indices.is_empty()
            && let Some(&fact) = self.facts.get(&id)
        {
            return Some(u32::from(fact));
        }
        if let Some(&value) = self.phis.get(&id) {
            return self.eval(value, indices, steps);
        }
        let inst = match self.defs.get(&id) {
            Some((_, inst)) => inst,
            None => self.globals.get(&id)?,
        };
        let operand = |i: usize| inst.operands[i].id_ref_any();
        let mut eval = |i: usize| self.eval(operand(i)?, &[], steps);
        let bool = |value: bool| Some(u32::from(value));

        match inst.class.opcode {
            Op::ConstantTrue => Some(1),
            Op::ConstantFalse | Op::ConstantNull => Some(0),
            Op::Constant => match inst.operands[..] {
                [Operand::LiteralBit32(value)] if self.is_u32(inst.result_type?) => Some(value),
                _ => None,
            },
            Op::CompositeConstruct | Op::ConstantComposite => {
                // Vectors can be constructed from other vectors, in which case operands do not
                // correspond to indices
                if self.globals.get(&inst.result_type?)?.class.opcode == Op::TypeVector {
                    return None;
                }
                let (&first, rest) = indices.split_first()?;
                self.eval(operand(first as usize)?, rest, steps)
            }
            Op::CompositeExtract => {
                let mut nested = literals(&inst.operands[1..]);
                nested.extend(indices);
                self.eval(operand(0)?, &nested, steps)
            }
            Op::CompositeInsert => {
                let inserted = literals(&inst.operands[2..]);
                if let Some(rest) = indices.strip_prefix(&inserted[..]) {
                    self.eval(operand(0)?, rest, steps)
                } else if inserted.starts_with(indices) {
                    None
                } else {
                    self.eval(operand(1)?, indices, steps)
                }
            }
            Op::Select => {
                let chosen = if eval(0)? != 0 { 1 } else { 2 };
                self.eval(operand(chosen)?, indices, steps)
            }
            Op::Bitcast => {
                let from = match self.defs.get(&operand(0)?) {
                    Some((_, inst)) => inst.result_type?,
                    None => self.globals.get(&operand(0)?)?.result_type?,
                };
                (self.is_u32(from) && self.is_u32(inst.result_type?)).then(|| eval(0))?
            }
            Op::LogicalNot => bool(eval(0)? == 0),
            Op::LogicalAnd => match (eval(0), eval(1)) {
                (Some(0), _) | (_, Some(0)) => Some(0),
                (Some(_), Some(_)) => Some(1),
                _ => None,
            },
            Op::LogicalOr => match (eval(0), eval(1)) {
                (Some(1), _) | (_, Some(1)) => Some(1),
                (Some(_), Some(_)) => Some(0),
                _ => None,
            },
            Op::IEqual | Op::LogicalEqual => bool(eval(0)? == eval(1)?),
            Op::INotEqual | Op::LogicalNotEqual => bool(eval(0)? != eval(1)?),
            Op::ULessThan => bool(eval(0)? < eval(1)?),
            Op::ULessThanEqual => bool(eval(0)? <= eval(1)?),
            Op::UGreaterThan => bool(eval(0)? > eval(1)?),
            Op::UGreaterThanEqual => bool(eval(0)? >= eval(1)?),
            _ => None,
        }
    }

    fn is_u32(&self, ty: Word) -> bool {
        self.globals.get(&ty).is_some_and(|ty| {
            ty.class.opcode == Op::TypeInt && ty.operands[0].unwrap_literal_bit32() == 32
        })
    }

    /// Make the value `id`, which is available at the end of the path, available at its start, by
    /// appending clones of instructions on the path to `cloned`.
    fn hoist(
        &self,
        header: &mut ModuleHeader,
        cloned: &mut Vec<Instruction>,
        hoisted: &mut FxHashMap<Word, Word>,
        id: Word,
    ) -> Option<Word> {
        if let Some(&id) = hoisted.get(&id) {
            return Some(id);
        }
        if let Some(&value) = self.phis.get(&id) {
            return self.hoist(header, cloned, hoisted, value);
        }
        let inst = match self.defs.get(&id) {
            Some((label, inst)) if self.visited.contains(label) => *inst,
            // Everything else that is available at the end of the path is available at its start too
            _ => return Some(id),
        };
        if !is_pure(inst.class.opcode) {
            return None;
        }
        let mut inst = inst.clone();
        for operand in &mut inst.operands {
            if let Some(id) = operand.id_ref_any_mut() {
                *id = self.hoist(header, cloned, hoisted, *id)?;
            }
        }
        let new_id = super::id(header);
        inst.result_id = Some(new_id);
        cloned.push(inst);
        hoisted.insert(id, new_id);
        Some(new_id)
    }
}

fn literals(operands: &[Operand]) -> Vec<u32> {
    operands
        .iter()
        .map(|operand| operand.unwrap_literal_bit32())
        .collect()
}

fn phi_value(phi: &Instruction, pred: Word) -> Option<Word> {
    phi.operands
        .chunks(2)
        .find(|incoming| incoming[1].unwrap_id_ref() == pred)
        .map(|incoming| incoming[0].unwrap_id_ref())
}

fn is_pure(opcode: Op) -> bool {
    matches!(
        opcode,
        Op::Undef
            | Op::AccessChain
            | Op::InBoundsAccessChain
            | Op::CompositeConstruct
            | Op::CompositeExtract
            | Op::CompositeInsert
            | Op::CopyObject
            | Op::Bitcast
            | Op::UConvert
            | Op::SConvert
            | Op::SNegate
            | Op::IAdd
            | Op::ISub
            | Op::IMul
            | Op::UDiv
            | Op::SDiv
            | Op::UMod
            | Op::SRem
            | Op::SMod
            | Op::ShiftLeftLogical
            | Op::ShiftRightLogical
            | Op::ShiftRightArithmetic
            | Op::BitwiseAnd
            | Op::BitwiseOr
            | Op::BitwiseXor
            | Op::Not
            | Op::LogicalAnd
            | Op::LogicalOr
            | Op::LogicalNot
            | Op::LogicalEqual
            | Op::LogicalNotEqual
            | Op::Select
            | Op::IEqual
            | Op::INotEqual
            | Op::ULessThan
            | Op::ULessThanEqual
            | Op::UGreaterThan
            | Op::UGreaterThanEqual
            | Op::SLessThan
            | Op::SLessThanEqual
            | Op::SGreaterThan
            | Op::SGreaterThanEqual
    )
}

fn definitions(func: &Function) -> FxHashMap<Word, (Word, &Instruction)> {
    func.blocks
        .iter()
        .flat_map(|block| {
            let label = block.label_id().unwrap();
            block
                .instructions
                .iter()
                .filter_map(move |inst| Some((inst.result_id?, (label, inst))))
        })
        .collect()
}

/// Conditions known in the block `label` due to branches dominating it.
fn dominating_facts(
    blocks: &FxHashMap<Word, &Block>,
    predecessors: &FxHashMap<Word, Vec<Word>>,
    mut label: Word,
) -> FxHashMap<Word, bool> {
    let mut facts = FxHashMap::default();
    while let Some(&[pred]) = predecessors.get(&label).map(Vec::as_slice) {
        let terminator = blocks[&pred].instructions.last().unwrap();
        if terminator.class.opcode == Op::BranchConditional {
            let [condition, if_true, if_false] =
                [0, 1, 2].map(|i| terminator.operands[i].unwrap_id_ref());
            if if_true != if_false {
                facts.entry(condition).or_insert(label == if_true);
            }
        }
        label = pred;
    }
    facts
}

/// Labels of blocks in the loop, branch at the end of which can go directly to the merge block.
fn find_exits(globals: &FxHashMap<Word, Instruction>, func: &Function, loop_: &Loop) -> Vec<Word> {
    let blocks = blocks_by_label(func);
    let defs = definitions(func);
    let predecessors = predecessors(func);

    loop_
        .can_exit
        .iter()
        .copied()
        .filter(|&label| {
            find_exit_path(globals, &blocks, &defs, &predecessors, loop_, label).is_some()
        })
        .collect()
}

/// Returns the path together with the label of its last block.
fn find_exit_path<'a>(
    globals: &'a FxHashMap<Word, Instruction>,
    blocks: &FxHashMap<Word, &Block>,
    defs: &'a FxHashMap<Word, (Word, &'a Instruction)>,
    predecessors: &FxHashMap<Word, Vec<Word>>,
    loop_: &Loop,
    label: Word,
) -> Option<(ExitPath<'a>, Word)> {
    let block = blocks[&label];
    let terminator = block.instructions.last().unwrap();
    if terminator.class.opcode != Op::Branch || loop_merge(block).is_some() {
        return None;
    }
    let target = terminator.operands[0].unwrap_id_ref();
    // Nothing to gain without other predecessors, the target would only become unreachable
    if target == loop_.merge || predecessors[&target].len() < 2 {
        return None;
    }
    let mut path = ExitPath {
        globals,
        defs,
        visited: FxHashSet::default(),
        phis: FxHashMap::default(),
        facts: dominating_facts(blocks, predecessors, label),
    };
    let last = path.follow(blocks, loop_.merge, label, target)?;
    Some((path, last))
}

/// Make sure values defined in the loop are only used after it through `OpPhi`s in the merge block,
/// since once there are more ways to reach the merge block, they might not dominate it anymore.
///
/// Returns `false` if that is not possible.
fn close_over_loop_values(
    header: &mut ModuleHeader,
    globals: &FxHashMap<Word, Instruction>,
    func: &mut Function,
    loop_: &Loop,
) -> bool {
    let defs = definitions(func);
    let mut escaping = Vec::new();
    let mut seen = FxHashSet::default();
    for block in &func.blocks {
        let label = block.label_id().unwrap();
        if loop_.body.contains(&label) {
            continue;
        }
        for inst in &block.instructions {
            if label == loop_.merge && inst.class.opcode == Op::Phi {
                continue;
            }
            for id in inst.operands.iter().filter_map(Operand::id_ref_any) {
                if let Some((def_label, def)) = defs.get(&id)
                    && loop_.body.contains(def_label)
                    && seen.insert(id)
                {
                    escaping.push((id, def.result_type.unwrap()));
                }
            }
        }
    }
    if escaping.is_empty() {
        return true;
    }
    if escaping.iter().any(|&(_, ty)| !can_be_phi(globals, ty)) {
        return false;
    }

    let preds = predecessors(func).remove(&loop_.merge).unwrap_or_default();
    let mut replacements = FxHashMap::default();
    let mut phis = Vec::new();
    for (id, ty) in escaping {
        let phi_id = super::id(header);
        replacements.insert(id, phi_id);
        let incoming = preds
            .iter()
            .flat_map(|&pred| [Operand::IdRef(id), Operand::IdRef(pred)])
            .collect();
        phis.push(Instruction::new(Op::Phi, Some(ty), Some(phi_id), incoming));
    }

    for block in &mut func.blocks {
        let label = block.label_id().unwrap();
        if loop_.body.contains(&label) {
            continue;
        }
        for inst in &mut block.instructions {
            if label == loop_.merge && inst.class.opcode == Op::Phi {
                continue;
            }
            for id in inst.operands.iter_mut().filter_map(Operand::id_ref_any_mut) {
                if let Some(&replacement) = replacements.get(id) {
                    *id = replacement;
                }
            }
        }
        if label == loop_.merge {
            block.instructions.splice(0..0, phis.drain(..));
        }
    }
    true
}

/// Pointers in `OpPhi` need variable pointers, opaque types are not allowed there at all.
fn can_be_phi(globals: &FxHashMap<Word, Instruction>, ty: Word) -> bool {
    let ty = &globals[&ty];
    match ty.class.opcode {
        Op::TypeBool | Op::TypeInt | Op::TypeFloat => true,
        Op::TypeVector | Op::TypeMatrix | Op::TypeArray => {
            can_be_phi(globals, ty.operands[0].unwrap_id_ref())
        }
        Op::TypeStruct => ty
            .operands
            .iter()
            .all(|field| can_be_phi(globals, field.unwrap_id_ref())),
        _ => false,
    }
}

fn thread_exit(
    header: &mut ModuleHeader,
    globals: &FxHashMap<Word, Instruction>,
    func: &mut Function,
    loop_: &Loop,
    label: Word,
) -> bool {
    let mut cloned = Vec::new();
    let (target, incoming) = {
        let blocks = blocks_by_label(func);
        let defs = definitions(func);
        let predecessors = predecessors(func);
        let Some((path, last)) =
            find_exit_path(globals, &blocks, &defs, &predecessors, loop_, label)
        else {
            return false;
        };
        let mut hoisted = FxHashMap::default();
        let incoming = blocks[&loop_.merge]
            .instructions
            .iter()
            .filter(|inst| inst.class.opcode == Op::Phi)
            .map(|phi| path.hoist(header, &mut cloned, &mut hoisted, phi_value(phi, last)?))
            .collect::<Option<Vec<_>>>();
        let Some(incoming) = incoming else {
            return false;
        };
        let terminator = blocks[&label].instructions.last().unwrap();
        (terminator.operands[0].unwrap_id_ref(), incoming)
    };

    let mut incoming = incoming.into_iter();
    for block in &mut func.blocks {
        let block_label = block.label_id().unwrap();
        if block_label == label {
            let mut terminator = block.instructions.pop().unwrap();
            terminator.operands[0] = Operand::IdRef(loop_.merge);
            block.instructions.append(&mut cloned);
            block.instructions.push(terminator);
        }
        let phis = block
            .instructions
            .iter_mut()
            .filter(|inst| inst.class.opcode == Op::Phi);
        if block_label == target {
            for phi in phis {
                let i = phi
                    .operands
                    .chunks(2)
                    .position(|incoming| incoming[1].unwrap_id_ref() == label)
                    .unwrap();
                phi.operands.drain(i * 2..i * 2 + 2);
            }
        } else if block_label == loop_.merge {
            for phi in phis {
                let value = incoming.next().unwrap();
                phi.operands
                    .extend([Operand::IdRef(value), Operand::IdRef(label)]);
            }
        }
    }
    true
}
