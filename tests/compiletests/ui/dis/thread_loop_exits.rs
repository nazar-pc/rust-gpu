// Test that loops over ranges are left as soon as the range is exhausted, instead of going through
// the `Option` returned from `Iterator::next()` and leaving the loop at the end of the iteration.

// build-pass
// compile-flags: -C llvm-args=--disassemble-entry=main
// normalize-stderr-test "\n\W*OpLine .*" -> ""
// normalize-stderr-test "\n\W*OpNoLine" -> ""

use spirv_std::spirv;

#[spirv(fragment)]
pub fn main(#[spirv(flat)] count: u32, out: &mut u32) {
    let mut sum = 0u32;
    for i in 0..count {
        sum ^= i;
    }
    *out = sum;
}
