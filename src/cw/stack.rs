//! Stack implementation
//!
//! A last-in-first-out (LIFO) stack built on `LinkedList`.

/// Last-in-first-out stack
///
/// Built on `LinkedList`; supports pushing to and popping from the top.
/// All operations run in O(1) time.
///
/// # Type parameters
///
/// * `T` - the element type stored in the stack
///
/// # Examples
///
/// ```rust
/// use rust_tools::cw::Stack;
///
/// let mut stack: Stack<i32> = Stack::new();
///
/// // Push
/// stack.push(1);
/// stack.push(2);
/// stack.push(3);
///
/// // Peek at the top element
/// assert_eq!(stack.top(), Some(&3));
///
/// // Pop
/// assert_eq!(stack.pop(), Some(3));
/// assert_eq!(stack.pop(), Some(2));
/// assert_eq!(stack.pop(), Some(1));
/// assert_eq!(stack.pop(), None);
/// ```
///
/// # Performance characteristics
///
/// - Time complexity:
///   - `push`: O(1)
///   - `pop`: O(1)
///   - `top`: O(1)
///   - `len`/`is_empty`: O(1)
/// - Space complexity: O(n)
pub struct Stack<T> {
    data: std::collections::LinkedList<T>,
}

impl<T> Stack<T> {
    /// Creates a new empty stack
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let stack: Stack<i32> = Stack::new();
    /// assert!(stack.is_empty());
    /// ```
    pub fn new() -> Self {
        Self {
            data: std::collections::LinkedList::new(),
        }
    }
}

impl<T> Default for Stack<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Stack<T> {
    /// Pushes an element onto the top
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// stack.push(2);
    /// assert_eq!(stack.len(), 2);
    /// ```
    pub fn push(&mut self, val: T) {
        self.data.push_back(val);
    }

    /// Removes and returns the element at the top
    ///
    /// Returns `None` if the stack is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// assert_eq!(stack.pop(), Some(1));
    /// assert_eq!(stack.pop(), None);
    /// ```
    pub fn pop(&mut self) -> Option<T> {
        self.data.pop_back()
    }

    /// Clears the stack
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// stack.push(2);
    /// stack.clear();
    /// assert!(stack.is_empty());
    /// ```
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// Returns the number of elements in the stack
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// stack.push(2);
    /// assert_eq!(stack.size(), 2);
    /// ```
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Returns the number of elements in the stack (alias method)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// assert_eq!(stack.len(), 1);
    /// ```
    pub fn len(&self) -> usize {
        self.size()
    }

    /// Checks whether the stack is empty
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// assert!(stack.is_empty());
    /// stack.push(1);
    /// assert!(!stack.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns a reference to the top element (without removing it)
    ///
    /// Returns `None` if the stack is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// stack.push(2);
    /// assert_eq!(stack.top(), Some(&2));
    /// ```
    pub fn top(&self) -> Option<&T> {
        self.data.back()
    }

    /// Returns an iterator over the stack
    ///
    /// Iterates from bottom to top.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// stack.push(2);
    /// stack.push(3);
    ///
    /// let vec: Vec<_> = stack.iter().collect();
    /// assert_eq!(vec, [&1, &2, &3]);
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter()
    }

    /// Extends the stack from an iterator
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.extend([1, 2, 3]);
    /// assert_eq!(stack.len(), 3);
    /// ```
    pub fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = T>,
    {
        self.data.extend(iter);
    }

    /// Converts the stack into a `Vec`
    ///
    /// This consumes the stack. Iteration order is bottom to top.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let mut stack = Stack::new();
    /// stack.push(1);
    /// stack.push(2);
    /// stack.push(3);
    ///
    /// let vec = stack.into_vec();
    /// assert_eq!(vec, vec![1, 2, 3]);
    /// ```
    pub fn into_vec(self) -> Vec<T> {
        self.data.into_iter().collect()
    }
}

impl<T> From<Vec<T>> for Stack<T> {
    /// Creates a stack from a `Vec`
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Stack;
    ///
    /// let vec = vec![1, 2, 3];
    /// let stack: Stack<i32> = Stack::from(vec);
    /// assert_eq!(stack.len(), 3);
    /// assert_eq!(stack.top(), Some(&3));
    /// ```
    fn from(v: Vec<T>) -> Self {
        let mut s = Stack::new();
        s.extend(v);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::Stack;

    #[test]
    fn test_stack_basic() {
        let mut s = Stack::new();
        assert!(s.is_empty());
        s.push(1);
        s.push(2);
        assert_eq!(s.top(), Some(&2));
        assert_eq!(s.iter().copied().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(s.pop(), Some(2));
        assert_eq!(s.pop(), Some(1));
        assert_eq!(s.pop(), None);
    }

    #[test]
    fn test_stack_from_vec() {
        let vec = vec![1, 2, 3];
        let mut s: Stack<i32> = Stack::from(vec);
        assert_eq!(s.pop(), Some(3));
        assert_eq!(s.pop(), Some(2));
        assert_eq!(s.pop(), Some(1));
    }

    #[test]
    fn test_stack_clear() {
        let mut s = Stack::new();
        s.push(1);
        s.push(2);
        s.clear();
        assert!(s.is_empty());
    }
}
