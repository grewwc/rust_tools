//! Common type definitions
//!
//! This module defines the high-performance collection types used widely across the project.

use std::{
    collections::{HashMap, HashSet},
    hash::BuildHasherDefault,
};

use rustc_hash::FxHasher;

/// High-performance HashMap type alias
///
/// Uses `FxHasher` (from the `rustc-hash` crate) as the hash function,
/// which is faster than the standard `HashMap` in most scenarios.
///
/// # Type parameters
///
/// * `K` - key type
/// * `V` - value type
///
/// # Examples
///
/// ```rust
/// use rust_tools::commonw::FastMap;
///
/// let mut map: FastMap<&str, i32> = FastMap::default();
/// map.insert("a", 1);
/// map.insert("b", 2);
/// map.insert("c", 3);
///
/// assert_eq!(map.get(&"a"), Some(&1));
/// assert_eq!(map.len(), 3);
/// ```
///
/// # Performance characteristics
///
/// - Average time complexity:
///   - insert: O(1)
///   - lookup: O(1)
///   - remove: O(1)
/// - Space complexity: O(n)
///
/// # Notes
///
/// - `FxHasher` is not cryptographically secure and is unsuitable where resistance to hash-collision attacks is required
/// - For most application scenarios, `FxHasher` offers better performance
///
/// # See also
///
/// - [`FastSet`] - HashSet type alias based on FxHasher
pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// High-performance HashSet type alias
///
/// Uses `FxHasher` (from the `rustc-hash` crate) as the hash function,
/// which is faster than the standard `HashSet` in most scenarios.
///
/// # Type parameters
///
/// * `T` - element type
///
/// # Examples
///
/// ```rust
/// use rust_tools::commonw::FastSet;
///
/// let mut set: FastSet<i32> = FastSet::default();
/// set.insert(1);
/// set.insert(2);
/// set.insert(3);
///
/// assert!(set.contains(&1));
/// assert!(!set.contains(&4));
/// assert_eq!(set.len(), 3);
/// ```
///
/// # Performance characteristics
///
/// - Average time complexity:
///   - insert: O(1)
///   - lookup: O(1)
///   - remove: O(1)
/// - Space complexity: O(n)
///
/// # Notes
///
/// - `FxHasher` is not cryptographically secure and is unsuitable where resistance to hash-collision attacks is required
/// - For most application scenarios, `FxHasher` offers better performance
///
/// # See also
///
/// - [`FastMap`] - HashMap type alias based on FxHasher
pub type FastSet<T> = HashSet<T, BuildHasherDefault<FxHasher>>;

#[cfg(test)]
mod tests {
    use super::{FastMap, FastSet};

    #[test]
    fn test_fast_map_basic() {
        let mut map: FastMap<&str, i32> = FastMap::default();
        map.insert("a", 1);
        map.insert("b", 2);

        assert_eq!(map.get(&"a"), Some(&1));
        assert_eq!(map.get(&"b"), Some(&2));
        assert_eq!(map.get(&"c"), None);
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn test_fast_set_basic() {
        let mut set: FastSet<i32> = FastSet::default();
        set.insert(1);
        set.insert(2);
        set.insert(3);

        assert!(set.contains(&1));
        assert!(set.contains(&2));
        assert!(!set.contains(&4));
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn test_fast_map_from_iter() {
        let map: FastMap<&str, i32> = [("a", 1), ("b", 2), ("c", 3)].into_iter().collect();
        assert_eq!(map.len(), 3);
        assert_eq!(map.get(&"a"), Some(&1));
    }

    #[test]
    fn test_fast_set_from_iter() {
        let set: FastSet<i32> = [1, 2, 3, 3, 2, 1].into_iter().collect();
        assert_eq!(set.len(), 3);
        assert!(set.contains(&1));
    }
}
