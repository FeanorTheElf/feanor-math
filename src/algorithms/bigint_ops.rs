use core::fmt;
use std::alloc::Allocator;
use std::cmp::{Ordering, max};

use serde::Deserializer;
use serde::de::{self, DeserializeSeed, Visitor};
use tracing::instrument;

use crate::seq::*;

type BlockInt = u64;
type DoubleBlockInt = u128;
const BLOCK_BITS: usize = u64::BITS as usize;

#[inline(always)]
fn expand<A: Allocator>(x: &mut Vec<BlockInt, A>, len: usize) {
    if len > x.len() {
        x.resize(len, 0)
    }
}

#[inline(always)]
fn split_block(x: DoubleBlockInt) -> (BlockInt, BlockInt) {
    ((x % (1 << BLOCK_BITS)) as BlockInt, (x / (1 << BLOCK_BITS)) as BlockInt)
}

#[inline(always)]
fn effective_length(data: &[BlockInt]) -> usize {
    let mut last_entry = data.len() as isize - 1;
    while last_entry >= 0 && data[last_entry as usize] == 0 {
        last_entry -= 1;
    }
    return (last_entry + 1) as usize;
}

#[stability::unstable(feature = "enable")]
pub fn truncate_zeros<A: Allocator>(data: &mut Vec<BlockInt, A>) {
    let mut last_entry = data.len() as isize - 1;
    while last_entry >= 0 && data[last_entry as usize] == 0 {
        last_entry -= 1;
    }
    data.truncate((last_entry + 1) as usize);
}

/// The core function, which computes `summand +/-= lhs * factor * 2**(intra_shift + block_shift *
/// BLOCK_BITS)`. This is a macro instead of standalone function, since the compiler previously
/// didn't always inline it properly. However, inlining is crucial so that unused parameters and
/// addition/subtracting case distinctions get optimized away; otherwise, the performance degrades
/// badly.
macro_rules! fma_small_impl {
    ($summand:expr, $operand:expr, $factor:expr, $block_shift:expr, $intra_shift:expr, $sub:literal, $truncate:literal) => {
        #[allow(unused_results)]
        {
            let operand = $operand;
            let factor = $factor;
            let summand = $summand;
            let block_shift = $block_shift;
            let intra_shift = $intra_shift;
            let keep_bits = BLOCK_BITS - intra_shift;
            let mut result_negative = false;

            expand(&mut *summand, operand.len() + block_shift + 2);
            assert!(summand.len() >= operand.len() + block_shift + 2);

            let add_with_carry = |summand_i: BlockInt, add_now: BlockInt, carry: bool| {
                if $sub {
                    summand_i.borrowing_sub(add_now, carry)
                } else {
                    summand_i.carrying_add(add_now, carry)
                }
            };

            let mut mul_carry: BlockInt = 0;
            // the bits of the previous block of `operand * factor` that were shifted out of it;
            // they occupy only the lowest `intra_shift` bits, so they can be combined with the
            // current block via `|` without overflow
            let mut shifted_out: BlockInt = 0;
            // carry resp. borrow bit of the addition resp. subtraction
            let mut overflow = false;

            for (operand_i, summand_i) in operand.iter().zip(&mut summand[block_shift..]) {
                let (add, new_mul_carry) =
                    split_block(*operand_i as DoubleBlockInt * factor as DoubleBlockInt + mul_carry as DoubleBlockInt);
                mul_carry = new_mul_carry;
                let add_now = (add << intra_shift) | shifted_out;
                shifted_out = if intra_shift > 0 { add >> keep_bits } else { 0 };
                (*summand_i, overflow) = add_with_carry(*summand_i, add_now, overflow);
            }

            let tail = &mut summand[(operand.len() + block_shift)..];
            assert!(tail.len() >= 2);
            let add_now = (mul_carry << intra_shift) | shifted_out;
            (tail[0], overflow) = add_with_carry(tail[0], add_now, overflow);
            let add_now = if intra_shift > 0 { mul_carry >> keep_bits } else { 0 };
            (tail[1], overflow) = add_with_carry(tail[1], add_now, overflow);
            for summand_i in &mut tail[2..] {
                if !overflow {
                    break;
                }
                (*summand_i, overflow) = add_with_carry(*summand_i, 0, overflow);
            }
            if overflow {
                if $sub {
                    summand.iter_mut().for_each(|x| *x = !*x);
                    bigint_add_small(summand, 1, 0);
                    result_negative = true;
                } else {
                    expand(summand, summand.len() + 1);
                    *summand.last_mut().unwrap() = 1;
                }
            }
            if $truncate {
                truncate_zeros(summand);
            }
            result_negative
        }
    };
    ($summand:expr, $operand:expr, $factor:expr, $block_shift:expr, $intra_shift:expr, $sub:literal) => {
        fma_small_impl!($summand, $operand, $factor, $block_shift, $intra_shift, $sub, true)
    };
}

#[stability::unstable(feature = "enable")]
pub fn bigint_add<A: Allocator>(summand: &mut Vec<u64, A>, operand: &[BlockInt], block_shift: usize) {
    fma_small_impl!(summand, operand, 1, block_shift, 0, false);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_fma_small<A: Allocator>(
    summand: &mut Vec<u64, A>,
    operand: &[BlockInt],
    factor: BlockInt,
    block_shift: usize,
) {
    fma_small_impl!(summand, operand, factor, block_shift, 0, false);
}

fn bigint_fma_small_notruncate<A: Allocator>(
    summand: &mut Vec<u64, A>,
    operand: &[BlockInt],
    factor: BlockInt,
    block_shift: usize,
) {
    fma_small_impl!(summand, operand, factor, block_shift, 0, false, false);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_add_shift<A: Allocator>(summand: &mut Vec<u64, A>, operand: &[BlockInt], shift: usize) {
    let block_shift = shift / BLOCK_BITS;
    let intra_shift = shift % BLOCK_BITS;
    fma_small_impl!(summand, operand, 1, block_shift, intra_shift, false);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_fma_small_shift<A: Allocator>(
    summand: &mut Vec<u64, A>,
    operand: &[BlockInt],
    factor: BlockInt,
    shift: usize,
) {
    let block_shift = shift / BLOCK_BITS;
    let intra_shift = shift % BLOCK_BITS;
    fma_small_impl!(summand, operand, factor, block_shift, intra_shift, false);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_sub<A: Allocator>(summand: &mut Vec<u64, A>, operand: &[BlockInt], block_shift: usize) -> bool {
    fma_small_impl!(summand, operand, 1, block_shift, 0, true)
}

fn bigint_sub_notruncate<A: Allocator>(summand: &mut Vec<u64, A>, operand: &[BlockInt], block_shift: usize) -> bool {
    fma_small_impl!(summand, operand, 1, block_shift, 0, true, false)
}

#[stability::unstable(feature = "enable")]
pub fn bigint_fms_small<A: Allocator>(
    summand: &mut Vec<u64, A>,
    operand: &[BlockInt],
    factor: BlockInt,
    block_shift: usize,
) -> bool {
    fma_small_impl!(summand, operand, factor, block_shift, 0, true)
}

fn bigint_fms_small_notruncate<A: Allocator>(
    summand: &mut Vec<u64, A>,
    operand: &[BlockInt],
    factor: BlockInt,
    block_shift: usize,
) -> bool {
    fma_small_impl!(summand, operand, factor, block_shift, 0, true, false)
}

#[stability::unstable(feature = "enable")]
pub fn bigint_sub_shift<A: Allocator>(summand: &mut Vec<u64, A>, operand: &[BlockInt], shift: usize) -> bool {
    let block_shift = shift / BLOCK_BITS;
    let intra_shift = shift % BLOCK_BITS;
    fma_small_impl!(summand, operand, 1, block_shift, intra_shift, true)
}

#[stability::unstable(feature = "enable")]
pub fn bigint_fms_small_shift<A: Allocator>(
    summand: &mut Vec<u64, A>,
    operand: &[BlockInt],
    factor: BlockInt,
    shift: usize,
) -> bool {
    let block_shift = shift / BLOCK_BITS;
    let intra_shift = shift % BLOCK_BITS;
    fma_small_impl!(summand, operand, factor, block_shift, intra_shift, true)
}

#[stability::unstable(feature = "enable")]
pub fn bigint_add_small<A: Allocator>(lhs: &mut Vec<BlockInt, A>, rhs: BlockInt, block_shift: usize) {
    fma_small_impl!(lhs, [rhs], 1, block_shift, 0, false);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_cmp(lhs: &[BlockInt], rhs: &[BlockInt]) -> Ordering {
    let llen = effective_length(lhs);
    let rlen = effective_length(rhs);
    match llen.cmp(&rlen) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            for i in (0..llen).rev() {
                match lhs[i].cmp(&rhs[i]) {
                    Ordering::Less => return Ordering::Less,
                    Ordering::Greater => return Ordering::Greater,
                    _ => {}
                }
            }
            return Ordering::Equal;
        }
    }
}

#[stability::unstable(feature = "enable")]
pub fn bigint_cmp_small(lhs: &[BlockInt], rhs: DoubleBlockInt) -> Ordering {
    bigint_cmp(
        lhs,
        &[
            (rhs & ((1 << BLOCK_BITS) - 1)) as BlockInt,
            (rhs >> BLOCK_BITS) as BlockInt,
        ],
    )
}

#[stability::unstable(feature = "enable")]
pub fn bigint_mul_small<A: Allocator>(lhs: &mut Vec<BlockInt, A>, factor: BlockInt) {
    let mut buffer = 0;
    let len = lhs.len();
    expand(lhs, lhs.len() + 1);
    for i in 0..len {
        let (new_value, new_buffer) =
            split_block(lhs[i] as DoubleBlockInt * factor as DoubleBlockInt + buffer as DoubleBlockInt);
        lhs[i] = new_value;
        buffer = new_buffer;
    }
    lhs[len] = buffer;
    truncate_zeros(lhs);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_lshift<A: Allocator>(lhs: &mut Vec<BlockInt, A>, power: usize) {
    let block_shift = power / BLOCK_BITS;
    let intra_shift = power % BLOCK_BITS;
    let kept = BLOCK_BITS - intra_shift;

    if intra_shift > 0 {
        let mut buffer = 0;
        let len = lhs.len();
        expand(lhs, lhs.len() + 1 + block_shift);
        for i in 0..len {
            let new_value = buffer | (lhs[i] << intra_shift);
            buffer = lhs[i] >> kept;
            lhs[i] = new_value;
        }
        lhs[len] = buffer;
    }
    _ = lhs.splice(0..0, (0..block_shift).map(|_| 0));
    truncate_zeros(lhs);
}

#[stability::unstable(feature = "enable")]
pub fn bigint_rshift<A: Allocator>(lhs: &mut Vec<BlockInt, A>, power: usize) {
    let block_shift = power / BLOCK_BITS;
    let intra_shift = power % BLOCK_BITS;
    let kept = BLOCK_BITS - intra_shift;

    _ = lhs.drain(0..usize::min(block_shift, lhs.len()));
    if intra_shift > 0 {
        let mut buffer = 0;
        let len = lhs.len();
        for i in (0..len).rev() {
            let new_value = buffer | (lhs[i] >> intra_shift);
            buffer = lhs[i] << kept;
            lhs[i] = new_value;
        }
    }
    truncate_zeros(lhs);
}

/// Computes `summand + lhs * rhs`
#[stability::unstable(feature = "enable")]
#[instrument(skip_all, level = "trace")]
pub fn bigint_fma<A: Allocator>(lhs: &[BlockInt], rhs: &[BlockInt], mut summand: Vec<BlockInt, A>) -> Vec<BlockInt, A> {
    expand(&mut summand, lhs.len() + rhs.len() + 1);
    for i in 0..effective_length(rhs) {
        bigint_fma_small_notruncate(&mut summand, lhs, rhs[i], i);
    }
    truncate_zeros(&mut summand);
    return summand;
}

/// Same as division_step, but for self_high == rhs_high == d
fn division_step_last<A: Allocator>(lhs: &mut Vec<BlockInt, A>, rhs: &[BlockInt], d: usize) -> u64 {
    assert!(lhs[d] != 0);
    assert!(rhs[d] != 0);

    let self_high_blocks: u128 = ((lhs[d] as u128) << BLOCK_BITS) | (lhs[d - 1] as u128);
    let rhs_high_blocks: u128 = ((rhs[d] as u128) << BLOCK_BITS) | (rhs[d - 1] as u128);

    if rhs_high_blocks == u128::MAX {
        if bigint_cmp(lhs, rhs) != Ordering::Less {
            assert!(!bigint_sub_notruncate(lhs, rhs, 0));
            return 1;
        } else {
            return 0;
        }
    } else {
        let mut quotient = (self_high_blocks / (rhs_high_blocks + 1)) as u64;
        assert!(!bigint_fms_small_notruncate(lhs, rhs, quotient, 0));

        if bigint_cmp(lhs.as_ref(), rhs.as_ref()) != Ordering::Less {
            assert!(!bigint_sub_notruncate(lhs, rhs, 0));
            quotient += 1;
        }
        if bigint_cmp(lhs.as_ref(), rhs.as_ref()) != Ordering::Less {
            assert!(!bigint_sub_notruncate(lhs, rhs, 0));
            quotient += 1;
        }

        debug_assert!(bigint_cmp(lhs.as_ref(), rhs) == Ordering::Less);
        return quotient;
    }
}

/// Finds some integer d such that subtracting d * rhs from self clears the top
/// block of self. self will be assigned the value after the subtraction and d
/// will be returned as d = (u * 2**block_bits + l) * 2**(k * block_bits)
/// where the return value is (u, l, k)
///
/// Complexity O(log(n))
fn division_step<A: Allocator>(
    lhs: &mut Vec<BlockInt, A>,
    rhs: &[BlockInt],
    lhs_high: usize,
    rhs_high: usize,
) -> (u64, u64, usize) {
    assert!(lhs_high > rhs_high);
    assert!(lhs[lhs_high] != 0);
    assert!(rhs[rhs_high] != 0);

    // the basic idea is as follows:
    // we know that for a and b, have a - a//(b+1) * b <= b + a/(b+1)
    // Hence, we perform two steps:
    //  - by choosing a and b as the top two blocks of lhs resp. lhs, achieve that a - a//(b+1) * b <= b
    //    + 2^k (where k = BLOCK_BITS); hence, lhs - a//(b+1) * rhs <= rhs + 2^k, and so possibly
    //    subtracting rhs achieves new_lhs <= rhs
    //  - by choosing a as the top two blocks and b as only the top block of lhs resp. lhs (now b <
    //    2^k), achieve that lhs - a//(b+1) * rhs < 2^k + 2^k = 2 * 2^k, and so after possibly
    //    subtracting rhs we find that the top block of lhs is cleared

    let mut result_upper = 0;
    let mut result_lower = 0;

    // first step
    {
        let lhs_high_blocks = ((lhs[lhs_high] as DoubleBlockInt) << BLOCK_BITS) | (lhs[lhs_high - 1] as DoubleBlockInt);
        let rhs_high_blocks = ((rhs[rhs_high] as DoubleBlockInt) << BLOCK_BITS) | (rhs[rhs_high - 1] as DoubleBlockInt);

        if rhs_high_blocks != DoubleBlockInt::MAX && lhs_high_blocks >= (rhs_high_blocks + 1) {
            let mut quotient = (lhs_high_blocks / (rhs_high_blocks + 1)) as u64;
            debug_assert!(quotient != 0);
            assert!(!bigint_fms_small_notruncate(lhs, rhs, quotient, lhs_high - rhs_high));

            let lhs_high_blocks =
                ((lhs[lhs_high] as DoubleBlockInt) << BLOCK_BITS) | (lhs[lhs_high - 1] as DoubleBlockInt);

            if lhs_high_blocks > rhs_high_blocks {
                assert!(!bigint_sub_notruncate(lhs, rhs, lhs_high - rhs_high));
                quotient += 1;
            }
            result_upper = quotient;
        }

        // this is what we wanted to achieve in the first step
        let lhs_high_blocks = ((lhs[lhs_high] as DoubleBlockInt) << BLOCK_BITS) | (lhs[lhs_high - 1] as DoubleBlockInt);
        debug_assert!(lhs_high_blocks <= rhs_high_blocks);
    }

    // second step
    {
        let lhs_high_blocks = ((lhs[lhs_high] as DoubleBlockInt) << BLOCK_BITS) | (lhs[lhs_high - 1] as DoubleBlockInt);
        let rhs_high_block = rhs[rhs_high] as DoubleBlockInt;

        if lhs[lhs_high] != 0 {
            let mut quotient = (lhs_high_blocks / (rhs_high_block + 1)) as BlockInt;
            assert!(!bigint_fms_small_notruncate(
                lhs,
                rhs,
                quotient,
                lhs_high - rhs_high - 1
            ));

            if lhs[lhs_high] != 0 {
                assert!(!bigint_sub_notruncate(lhs, rhs, lhs_high - rhs_high - 1));
                quotient += 1;
            }
            result_lower = quotient;
        }

        debug_assert!(lhs[lhs_high] == 0);
    }
    return (result_upper, result_lower, lhs_high - rhs_high - 1);
}

/// Calculates abs(self) = abs(self) % abs(rhs) and returns the quotient
/// of the division abs(self) / abs(rhs).
///
/// Complexity O(log(n)^2)
#[stability::unstable(feature = "enable")]
#[instrument(skip_all, level = "trace")]
pub fn bigint_div<A: Allocator>(
    lhs: &mut Vec<BlockInt, A>,
    rhs: &[BlockInt],
    mut out: Vec<BlockInt, A>,
) -> Vec<BlockInt, A> {
    assert!(effective_length(rhs) > 0);

    out.clear();
    let rhs_len = effective_length(rhs);
    if rhs_len == 1 {
        let rem = bigint_div_small(lhs, rhs[0]);
        let lhs_len = effective_length(lhs);
        for i in 0..lhs_len {
            out.push(lhs[i]);
            lhs[i] = 0;
        }
        expand(lhs, 1);
        lhs[0] = rem;
        truncate_zeros(lhs);
        return out;
    } else {
        let mut lhs_len = effective_length(lhs);
        if lhs_len < rhs_len {
            return out;
        }
        expand(&mut out, (lhs_len + 1).saturating_sub(rhs_len));
        while lhs_len > rhs_len {
            if lhs[lhs_len - 1] != 0 {
                let (quo_upper, quo_lower, quo_power) = division_step(lhs, rhs.as_ref(), lhs_len - 1, rhs_len - 1);
                out[quo_power] = quo_lower;
                bigint_add(&mut out, &[quo_upper][..], quo_power + 1);
                debug_assert!(lhs[lhs_len - 1] == 0);
            }
            lhs_len -= 1;
        }
        debug_assert!(lhs_len == rhs_len);
        let quo = if lhs[lhs_len - 1] != 0 {
            division_step_last(lhs, rhs, lhs_len - 1)
        } else {
            0
        };
        bigint_add(&mut out, &[quo], 0);
        truncate_zeros(lhs);
        return out;
    }
}

/// Calculates self /= divisor and returns the remainder of the division.
#[stability::unstable(feature = "enable")]
pub fn bigint_div_small<A: Allocator>(lhs: &mut Vec<BlockInt, A>, rhs: BlockInt) -> BlockInt {
    assert!(rhs != 0);
    let lhs_len = effective_length(lhs);
    if lhs_len == 0 {
        return 0;
    } else {
        let (quo, rem) = (lhs[lhs_len - 1] / rhs, lhs[lhs_len - 1] % rhs);
        let mut buffer = rem as DoubleBlockInt;
        lhs[lhs_len - 1] = quo;
        for i in (0..(lhs_len - 1)).rev() {
            buffer = (buffer << BLOCK_BITS) | (lhs[i] as DoubleBlockInt);
            let (quo, rem) = (buffer / rhs as DoubleBlockInt, buffer % rhs as DoubleBlockInt);
            debug_assert!(quo <= BlockInt::MAX as DoubleBlockInt);
            lhs[i] = quo as BlockInt;
            buffer = rem;
        }
        if lhs[lhs_len - 1] == 0 {
            lhs.truncate(lhs_len - 1);
        }
        return buffer as BlockInt;
    }
}

/// Deserializes a 2-element tuple, consisting of a sign bit and a list of bytes
/// in little endian order to represent a number.
/// The list of bytes is converted into a `T` by the given closure, and the resulting
/// tuple is returned.
///
/// The main difference between using this function and `<(bool, &serde_bytes::Bytes)>::deserialize`
/// is that this function can accept a byte array with a shorter lifetime.
#[stability::unstable(feature = "enable")]
#[instrument(skip_all, level = "trace")]
pub fn deserialize_bigint_from_bytes<'de, D, F, T>(deserializer: D, from_bytes: F) -> Result<(bool, T), D::Error>
where
    D: Deserializer<'de>,
    F: FnOnce(&[u8]) -> T,
{
    struct ResultVisitor<F, T>
    where
        F: FnOnce(&[u8]) -> T,
    {
        from_bytes: F,
    }
    impl<'de, F, T> Visitor<'de> for ResultVisitor<F, T>
    where
        F: FnOnce(&[u8]) -> T,
    {
        type Value = (bool, T);

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "a sign bit as `bool` and a list of bytes in little endian order")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let is_negative = seq.next_element()?;
            if is_negative.is_none() {
                return Err(de::Error::invalid_length(
                    0,
                    &"expected a sign bit as `bool`" as &'static dyn de::Expected,
                ));
            }
            let is_negative: bool = is_negative.unwrap();

            struct BytesVisitor<F, T>
            where
                F: FnOnce(&[u8]) -> T,
            {
                from_bytes: F,
            }
            impl<'de, F, T> Visitor<'de> for BytesVisitor<F, T>
            where
                F: FnOnce(&[u8]) -> T,
            {
                type Value = T;

                fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                    write!(f, "a list of bytes in little endian order")
                }

                fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
                where
                    E: de::Error,
                {
                    Ok((self.from_bytes)(v))
                }
            }
            struct DeserializeBytes<F, T>
            where
                F: FnOnce(&[u8]) -> T,
            {
                from_bytes: F,
            }
            impl<'de, F, T> DeserializeSeed<'de> for DeserializeBytes<F, T>
            where
                F: FnOnce(&[u8]) -> T,
            {
                type Value = T;

                fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
                where
                    D: Deserializer<'de>,
                {
                    deserializer.deserialize_bytes(BytesVisitor {
                        from_bytes: self.from_bytes,
                    })
                }
            }

            let data = seq.next_element_seed(DeserializeBytes {
                from_bytes: self.from_bytes,
            })?;
            if data.is_none() {
                return Err(de::Error::invalid_length(
                    1,
                    &"expected a representation of the number as list of little endian bytes"
                        as &'static dyn de::Expected,
                ));
            }
            let data: T = data.unwrap();

            return Ok((is_negative, data));
        }
    }
    return deserializer.deserialize_tuple(2, ResultVisitor { from_bytes });
}

#[cfg(test)]
mod tests {
    use std::alloc::Global;

    use super::*;

    fn truncate_zeros(mut x: Vec<BlockInt>) -> Vec<BlockInt> {
        x.truncate(x.len() - x.iter().rev().take_while(|a| **a == 0).count());
        return x;
    }

    fn parse(s: &str, base: u32) -> Vec<BlockInt> {
        use crate::prelude::*;
        use crate::ring_impls::rust_bigint::RustBigIntRing;

        truncate_zeros(
            RustBigIntRing::RING
                .get_ring()
                .abs_base_u64_repr(&RustBigIntRing::RING.parse(s, base).unwrap(), Global),
        )
    }

    #[test]
    fn test_sub() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("923645871236598172365987287530543", 10);
        let y = parse("58430657823473456743684735863478", 10);
        let z = parse("865215213413124715622302551667065", 10);
        assert!(!bigint_sub(&mut x, &y, 0));
        assert_eq!(truncate_zeros(z), truncate_zeros(x));

        let x = parse("4294836225", 10);
        let mut y = parse("4294967297", 10);
        let z = parse("131072", 10);
        assert!(!bigint_sub(&mut y, &x, 0));
        assert_eq!(truncate_zeros(y), truncate_zeros(z));
    }

    #[test]
    fn test_sub_with_carry() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("1000000000000000000", 16);
        let y = parse("FFFFFFFFFFFFFFFF00", 16);
        assert!(!bigint_sub(&mut x, &y, 0));
        assert_eq!(vec![256], truncate_zeros(x));
    }

    #[test]
    fn test_add() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("923645871236598172365987287530543", 10);
        let y = parse("58430657823473456743684735863478", 10);
        let z = parse("982076529060071629109672023394021", 10);
        bigint_add(&mut x, &y, 0);
        assert_eq!(truncate_zeros(z), truncate_zeros(x));
    }

    #[test]
    fn test_add_with_carry() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("1BC00000000000000BC", 16);
        let y = parse("FFFFFFFFFFFFFFFF0000000000000000BC", 16);
        let z = parse("10000000000000000BC0000000000000178", 16);
        bigint_add(&mut x, &y, 0);
        assert_eq!(truncate_zeros(z), truncate_zeros(x));
    }

    #[test]
    fn test_mul() {
        feanor_tracing::DelayedLogger::init_test();
        let x = parse("57873674586797895671345345", 10);
        let y = parse(
            "21308561789045691782534873921650342768903561413264128756389247568729346542359871235465",
            10,
        );
        let z = parse(
            "1233204770891906354921751949503652431220138020953161094405729272872607166072371117664593787957056214903826660425",
            10,
        );
        assert_eq!(truncate_zeros(z), truncate_zeros(bigint_fma(&x, &y, Vec::new())));
    }

    #[test]
    fn test_fma() {
        feanor_tracing::DelayedLogger::init_test();
        let x = parse("543929578293075482904560982347609823468792", 10);
        let y = parse("598147578092315980234089723484389243859743", 10);
        let a = parse("98734435342", 10);
        let z = parse(
            "325350159908777866468983871740437853305599423427707736569559476320508903561720075798",
            10,
        );
        assert_eq!(truncate_zeros(z), truncate_zeros(bigint_fma(&x, &y, a)));
    }

    #[test]
    fn test_div_no_remainder() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("578435387FF0582367863200000000000000000000", 16);
        let y = parse("200000000000000000000", 16);
        let z = parse("2BC21A9C3FF82C11B3C319", 16);
        let quotient = bigint_div(&mut x, &y, Vec::new());
        assert_eq!(Vec::<BlockInt>::new(), truncate_zeros(x));
        assert_eq!(truncate_zeros(z), truncate_zeros(quotient));
    }

    #[test]
    fn test_div_with_remainder() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("578435387FF0582367863200000000007651437856", 16);
        let y = parse("200000000000000000000", 16);
        let z = parse("2BC21A9C3FF82C11B3C319", 16);
        let r = parse("7651437856", 16);
        let quotient = bigint_div(&mut x, &y, Vec::new());
        assert_eq!(truncate_zeros(r), truncate_zeros(x));
        assert_eq!(truncate_zeros(z), truncate_zeros(quotient));
    }

    #[test]
    fn test_div_big() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse(
            "581239456149785691238569872349872348569871269871234657986123987237865847935698734296434575367565723846982523852347",
            10,
        );
        let y = parse(
            "903852718907268716125180964783634518356783568793426834569872365791233387356325",
            10,
        );
        let q = parse("643068769934649368349591185247155725", 10);
        let r = parse(
            "265234469040774335115597728873888165088018116561138613092906563355599185141722",
            10,
        );
        let actual = bigint_div(&mut x, &y, Vec::new());
        assert_eq!(truncate_zeros(r), truncate_zeros(x));
        assert_eq!(truncate_zeros(q), truncate_zeros(actual));

        let mut x = vec![0, 0, 0, 0, 1];
        let y = parse("170141183460469231731687303715884105727", 10);
        let q = parse("680564733841876926926749214863536422916", 10);
        let r = vec![4];
        let actual = bigint_div(&mut x, &y, Vec::new());
        assert_eq!(truncate_zeros(r), truncate_zeros(x));
        assert_eq!(truncate_zeros(q), truncate_zeros(actual));
    }

    #[test]
    fn test_div_last_block_overflow() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse(
            "3227812347608635737069898965003764842912132241036529391038324195675809527521051493287056691600172289294878964965934366720",
            10,
        );
        let y = parse("302231454903657293676544", 10);
        let q = parse(
            "10679935179604550411975108530847760573013522611783263849735208039111098628903202750114810434682880",
            10,
        );
        let quotient = bigint_div(&mut x, &y, Vec::new());
        assert_eq!(truncate_zeros(q), truncate_zeros(quotient));
        assert_eq!(Vec::<BlockInt>::new(), truncate_zeros(x));
    }

    #[test]
    fn test_div_small() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse(
            "891023591340178345678931246518793456983745682137459364598623489512389745698237456890239238476873429872346579",
            10,
        );
        let q = parse(
            "255380794307875708133829534685810678413226048190730686328066348384175908769916152734376393945793473738133",
            10,
        );
        _ = bigint_div_small(&mut x, 3489);
        assert_eq!(truncate_zeros(q), truncate_zeros(x));
    }

    #[test]
    fn test_bigint_rshift() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("9843a756781b34567f81394", 16);
        let z = parse("9843a756781b34567", 16);
        bigint_rshift(&mut x, 24);
        assert_eq!(truncate_zeros(x), truncate_zeros(z));

        let mut x = parse("9843a756781b34567f81394", 16);
        bigint_rshift(&mut x, 1000);
        assert_eq!(truncate_zeros(x), Vec::<u64>::new());
    }

    #[test]
    fn test_bigint_lshift() {
        feanor_tracing::DelayedLogger::init_test();
        let mut x = parse("2", 10);
        bigint_lshift(&mut x, 0);
        assert_eq!(parse("2", 10), truncate_zeros(x));

        let mut x = parse("4829192", 10);
        bigint_lshift(&mut x, 3);
        assert_eq!(parse("38633536", 10), truncate_zeros(x));

        let mut x = parse("4829192", 10);
        bigint_lshift(&mut x, 64);
        assert_eq!(parse("89082868906805576987574272", 10), truncate_zeros(x));
    }

    #[test]
    fn test_bigint_fma_small() {
        feanor_tracing::DelayedLogger::init_test();
        let mut z = vec![];
        bigint_fma_small(&mut z, &[0x1], 0x1, 0);
        assert_eq!(&z, &[0x1]);
        bigint_fma_small(&mut z, &[0x100000001], 0x100000000, 0);
        assert_eq!(&z, &[0x100000001, 0x1]);
        bigint_fma_small(&mut z, &[0xFFFF, 0x1], 0x1, 1);
        assert_eq!(&z, &[0x100000001, 0x10000, 0x1]);
        bigint_fma_small(&mut z, &[0xFFFFFFFF], 0x100000000, 0);
        assert_eq!(&z, &[0x1, 0x10001, 0x1]);

        let mut z = vec![0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF];
        bigint_fma_small(&mut z, &[0x1], 0x1, 0);
        assert_eq!(&z, &[0, 0, 0, 0x1]);
    }

    #[test]
    fn test_bigint_fms_small() {
        feanor_tracing::DelayedLogger::init_test();
        let mut z = vec![];
        assert!(bigint_fms_small(&mut z, &[0x1], 0x1, 0));
        assert_eq!(&z, &[0x1]);
        assert!(bigint_fms_small(&mut z, &[0x100000001], 0x100000000, 0));
        assert_eq!(&z, &[0xFFFFFFFF, 0x1]);
        assert!(!bigint_fms_small(&mut z, &[0xFFFF], 0x10000, 0));
        assert_eq!(&z, &[0xFFFF, 0x1]);
        assert!(!bigint_fms_small(&mut z, &[0x10000], 0x1, 0));
        assert_eq!(&z, &[0xFFFFFFFFFFFFFFFF]);

        let mut z = vec![0, 0, 0, 0, 0, 0x1];
        assert!(!bigint_fms_small(&mut z, &[0x1], 0x1, 0));
        assert_eq!(
            &z,
            &[
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF
            ]
        );

        let mut z = vec![0x1];
        assert!(bigint_fms_small(&mut z, &[0, 0, 0, 0, 0, 0x1], 0x1, 0));
        assert_eq!(
            &z,
            &[
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF
            ]
        );
    }
}
