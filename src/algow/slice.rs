//! Slice algorithm utilities
//!
//! Provides binary-search algorithms for sorted slices.

/// Binary search for the left boundary (first position >= target)
///
/// Finds the position of the first element >= `target` in a sorted slice.
/// If all elements are less than `target`, returns the slice length.
///
/// # Type parameters
///
/// * `T` - element type, must implement `PartialOrd`
///
/// # Arguments
///
/// * `arr` - sorted slice (ascending)
/// * `target` - the target value to find
///
/// # Returns
///
/// Returns the index of the first element >= `target`, or the slice length if none exists.
///
/// # Examples
///
/// ```rust
/// use rust_tools::algow::bisect_left;
///
/// let arr = [1, 3, 5, 7, 9];
///
/// // position equal to the target
/// assert_eq!(bisect_left(&arr, &5), 2);
///
/// // first position greater than the target
/// assert_eq!(bisect_left(&arr, &6), 3);
///
/// // target is less than all elements
/// assert_eq!(bisect_left(&arr, &0), 0);
///
/// // target is greater than all elements
/// assert_eq!(bisect_left(&arr, &10), 5);
///
/// // with duplicates, returns the first occurrence
/// let arr_with_dups = [1, 3, 3, 3, 5];
/// assert_eq!(bisect_left(&arr_with_dups, &3), 1);
/// ```
///
/// # Performance characteristics
///
/// - Time complexity: O(log n)
/// - Space complexity: O(1)
///
/// # Notes
///
/// - The input slice must be sorted ascending; otherwise the result is undefined
/// - For an empty slice, always returns 0
///
/// # See also
///
/// - [`bisect_right`] - find the right boundary (first position > target)
pub fn bisect_left<T: PartialOrd>(arr: &[T], target: &T) -> usize {
    if arr.is_empty() {
        return 0;
    }
    let (mut lo, mut hi) = (0_usize, arr.len());
    while lo < hi {
        let mid = (hi - lo) / 2 + lo;
        if target > &arr[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Binary search for the right boundary (first position > target)
///
/// Finds the position of the first element > `target` in a sorted slice.
/// If all elements are <= `target`, returns the slice length.
///
/// # Type parameters
///
/// * `T` - element type, must implement `PartialOrd`
///
/// # Arguments
///
/// * `arr` - sorted slice (ascending)
/// * `target` - the target value to find
///
/// # Returns
///
/// Returns the index of the first element > `target`, or the slice length if none exists.
///
/// # Examples
///
/// ```rust
/// use rust_tools::algow::bisect_right;
///
/// let arr = [1, 3, 5, 7, 9];
///
/// // first position greater than the target
/// assert_eq!(bisect_right(&arr, &5), 3);
///
/// // target equals an element: returns the position after it
/// assert_eq!(bisect_right(&arr, &1), 1);
///
/// // target is less than all elements
/// assert_eq!(bisect_right(&arr, &0), 0);
///
/// // target is greater than all elements
/// assert_eq!(bisect_right(&arr, &10), 5);
///
/// // with duplicates, returns the position after the last occurrence
/// let arr_with_dups = [1, 3, 3, 3, 5];
/// assert_eq!(bisect_right(&arr_with_dups, &3), 4);
/// ```
///
/// # Performance characteristics
///
/// - Time complexity: O(log n)
/// - Space complexity: O(1)
///
/// # Notes
///
/// - The input slice must be sorted ascending; otherwise the result is undefined
/// - For an empty slice, always returns 0
///
/// # See also
///
/// - [`bisect_left`] - find the left boundary (first position >= target)
pub fn bisect_right<T: PartialOrd>(arr: &[T], target: &T) -> usize {
    if arr.is_empty() {
        return 0;
    }

    let (mut lo, mut hi) = (0_usize, arr.len());
    while lo < hi {
        let mid = (hi - lo) / 2 + lo;
        if target < &arr[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::{bisect_left, bisect_right};

    #[test]
    fn test_bisect_left_basic() {
        let arr = [1, 3, 5, 7, 9];
        assert_eq!(bisect_left(&arr, &5), 2);
        assert_eq!(bisect_left(&arr, &6), 3);
        assert_eq!(bisect_left(&arr, &0), 0);
        assert_eq!(bisect_left(&arr, &10), 5);
    }

    #[test]
    fn test_bisect_left_with_duplicates() {
        let arr = [1, 3, 3, 3, 5];
        assert_eq!(bisect_left(&arr, &3), 1);
    }

    #[test]
    fn test_bisect_left_empty() {
        let arr: [i32; 0] = [];
        assert_eq!(bisect_left(&arr, &5), 0);
    }

    #[test]
    fn test_bisect_right_basic() {
        let arr = [1, 3, 5, 7, 9];
        assert_eq!(bisect_right(&arr, &5), 3);
        assert_eq!(bisect_right(&arr, &6), 3);
        assert_eq!(bisect_right(&arr, &0), 0);
        assert_eq!(bisect_right(&arr, &10), 5);
    }

    #[test]
    fn test_bisect_right_with_duplicates() {
        let arr = [1, 3, 3, 3, 5];
        assert_eq!(bisect_right(&arr, &3), 4);
    }

    #[test]
    fn test_bisect_right_empty() {
        let arr: [i32; 0] = [];
        assert_eq!(bisect_right(&arr, &5), 0);
    }

    #[test]
    fn test_bisect_with_strings() {
        let arr = ["apple", "banana", "cherry", "date"];
        assert_eq!(bisect_left(&arr, &"cherry"), 2);
        assert_eq!(bisect_right(&arr, &"cherry"), 3);
    }
}
