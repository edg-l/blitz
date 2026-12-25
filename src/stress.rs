//! Makes the compiler choose differently, for a search that wants its rare paths taken.
//!
//! `BLITZ_STRESS=<seed>` varies what a correct compiler may choose freely: how many
//! registers the splitter plans for and in which order the allocator hands them out, the
//! scheduler's order, which of several equal forms extraction takes, and which passes run. The
//! program has to behave the same under every seed, so an answer that changes is a bug
//! in the compiler, though perhaps one no ordinary compile reaches.
//!
//! `BLITZ_STRESS=<seed>:regs,passes` varies only the parts named, which is how a finding
//! is narrowed down. The parts are the variants of [`Part`]. `tests/hunt.sh` is the user.

use std::sync::OnceLock;

/// One kind of choice a seed varies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    /// The number of registers planned for, and the order they are handed out in.
    Regs,
    /// The list scheduler's order.
    Order,
    /// What each node costs extraction.
    Forms,
    /// Which passes run.
    Passes,
    /// Which instructions past the baseline are used, of those this processor has.
    Cpu,
}

const PARTS: [(&str, Part); 5] = [
    ("regs", Part::Regs),
    ("order", Part::Order),
    ("forms", Part::Forms),
    ("passes", Part::Passes),
    ("cpu", Part::Cpu),
];

struct Stress {
    seed: u64,
    parts: Vec<Part>,
}

/// Reads `<seed>` or `<seed>:<part>,<part>`.
fn parse(spec: &str) -> Result<Stress, String> {
    let (seed, parts) = spec.split_once(':').unwrap_or((spec, ""));
    let seed = seed
        .parse()
        .map_err(|_| format!("BLITZ_STRESS: `{seed}` is not a seed"))?;
    let named = parts
        .split(',')
        .filter(|name| !name.is_empty())
        .map(|name| {
            PARTS
                .iter()
                .find(|(known, _)| *known == name)
                .map(|&(_, part)| part)
                .ok_or_else(|| format!("BLITZ_STRESS: unknown part `{name}`"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parts = if named.is_empty() {
        // Two parts in three, so that some programs meet one kind of pressure alone.
        let all = PARTS.iter().map(|&(_, part)| part);
        all.filter(|&part| !mix(seed, part as u64).is_multiple_of(3))
            .collect()
    } else {
        named
    };
    Ok(Stress { seed, parts })
}

/// Returns a number that depends on every bit of both arguments (SplitMix64's finalizer).
pub(crate) fn mix(seed: u64, salt: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(salt.wrapping_mul(0xd6e8_feb8_6659_fd93));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Returns a random number for `salt` where `part` is being varied. The same salt gets
/// the same number throughout a compilation.
pub(crate) fn choice(part: Part, salt: u64) -> Option<u64> {
    static STRESS: OnceLock<Option<Stress>> = OnceLock::new();
    let stress = STRESS
        .get_or_init(|| {
            let spec = std::env::var("BLITZ_STRESS").ok()?;
            Some(parse(&spec).unwrap_or_else(|problem| panic!("{problem}")))
        })
        .as_ref()?;
    let salt = salt.wrapping_mul(PARTS.len() as u64) + part as u64;
    stress
        .parts
        .contains(&part)
        .then(|| mix(stress.seed, salt.wrapping_add(PARTS.len() as u64)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spec_names_a_seed_and_the_parts_to_vary() {
        let stress = parse("7:regs,forms").expect("parses");
        assert_eq!(stress.seed, 7);
        assert_eq!(stress.parts, [Part::Regs, Part::Forms]);
        assert!(parse("7:reg").is_err());
        assert!(parse("x").is_err());
    }

    #[test]
    fn a_bare_seed_varies_each_part_for_some_seeds_and_not_for_others() {
        for (name, part) in PARTS {
            let varied = (0..100)
                .filter(|seed| {
                    parse(&seed.to_string())
                        .expect("parses")
                        .parts
                        .contains(&part)
                })
                .count();
            assert!((40..95).contains(&varied), "{name}: {varied} of 100");
        }
    }
}
