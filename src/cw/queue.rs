//! Queue implementation
//!
//! A first-in-first-out (FIFO) queue built on `LinkedList`.

use std::collections::LinkedList;

/// First-in-first-out queue
///
/// Built on `LinkedList`; supports enqueueing at the tail and dequeueing from the head.
/// All operations run in O(1) time.
///
/// # Type parameters
///
/// * `T` - the element type stored in the queue
///
/// # Examples
///
/// ```rust
/// use rust_tools::cw::Queue;
///
/// let mut queue: Queue<i32> = Queue::new();
///
/// // Enqueue
/// queue.enqueue(1);
/// queue.enqueue(2);
/// queue.enqueue(3);
///
/// // Peek at the front and back elements
/// assert_eq!(queue.front(), Some(&1));
/// assert_eq!(queue.back(), Some(&3));
///
/// // Dequeue
/// assert_eq!(queue.dequeue(), Some(1));
/// assert_eq!(queue.dequeue(), Some(2));
/// assert_eq!(queue.dequeue(), Some(3));
/// assert_eq!(queue.dequeue(), None);
/// ```
///
/// # Performance characteristics
///
/// - Time complexity:
///   - `enqueue`: O(1)
///   - `dequeue`: O(1)
///   - `front`/`back`: O(1)
///   - `len`/`is_empty`: O(1)
/// - Space complexity: O(n)
pub struct Queue<T> {
    data: LinkedList<T>,
}

impl<T> Queue<T> {
    /// Creates a new empty queue
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let queue: Queue<i32> = Queue::new();
    /// assert!(queue.is_empty());
    /// ```
    pub fn new() -> Self {
        Queue {
            data: LinkedList::new(),
        }
    }
}

impl<T> Default for Queue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Queue<T> {
    /// Adds an element to the tail (enqueue)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// assert_eq!(queue.len(), 2);
    /// ```
    pub fn enqueue(&mut self, val: T) {
        self.data.push_back(val);
    }

    /// Removes and returns the element at the head (dequeue)
    ///
    /// Returns `None` if the queue is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// assert_eq!(queue.dequeue(), Some(1));
    /// assert_eq!(queue.dequeue(), None);
    /// ```
    pub fn dequeue(&mut self) -> Option<T> {
        self.data.pop_front()
    }

    /// Clears the queue
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// queue.clear();
    /// assert!(queue.is_empty());
    /// ```
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// Returns the number of elements in the queue
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// assert_eq!(queue.size(), 2);
    /// ```
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Returns the number of elements in the queue (alias method)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// assert_eq!(queue.len(), 1);
    /// ```
    pub fn len(&self) -> usize {
        self.size()
    }

    /// Checks whether the queue is empty
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// assert!(queue.is_empty());
    /// queue.enqueue(1);
    /// assert!(!queue.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns a reference to the front element (without removing it)
    ///
    /// Returns `None` if the queue is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// assert_eq!(queue.front(), Some(&1));
    /// ```
    pub fn front(&self) -> Option<&T> {
        self.data.front()
    }

    /// Returns a reference to the back element (without removing it)
    ///
    /// Returns `None` if the queue is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// assert_eq!(queue.back(), Some(&2));
    /// ```
    pub fn back(&self) -> Option<&T> {
        self.data.back()
    }

    /// Returns an iterator over the queue
    ///
    /// Iterates from front to back.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// queue.enqueue(3);
    ///
    /// let vec: Vec<_> = queue.iter().collect();
    /// assert_eq!(vec, [&1, &2, &3]);
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter()
    }

    /// Extends the queue from an iterator
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.extend([1, 2, 3]);
    /// assert_eq!(queue.len(), 3);
    /// ```
    pub fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = T>,
    {
        self.data.extend(iter);
    }

    /// Converts the queue into a `Vec`
    ///
    /// This consumes the queue.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let mut queue = Queue::new();
    /// queue.enqueue(1);
    /// queue.enqueue(2);
    /// queue.enqueue(3);
    ///
    /// let vec = queue.into_vec();
    /// assert_eq!(vec, vec![1, 2, 3]);
    /// ```
    pub fn into_vec(self) -> Vec<T> {
        self.data.into_iter().collect()
    }
}

impl<T> From<Vec<T>> for Queue<T> {
    /// Creates a queue from a `Vec`
    ///
    /// # Examples
    ///
    /// ```rust
    /// use rust_tools::cw::Queue;
    ///
    /// let vec = vec![1, 2, 3];
    /// let queue: Queue<i32> = Queue::from(vec);
    /// assert_eq!(queue.len(), 3);
    /// assert_eq!(queue.front(), Some(&1));
    /// ```
    fn from(v: Vec<T>) -> Self {
        Self {
            data: v.into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Queue;

    #[test]
    fn test_queue_basic() {
        let mut q = Queue::new();
        assert!(q.is_empty());
        q.enqueue(1);
        q.enqueue(2);
        assert_eq!(q.front(), Some(&1));
        assert_eq!(q.back(), Some(&2));
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(q.dequeue(), Some(1));
        assert_eq!(q.dequeue(), Some(2));
        assert_eq!(q.dequeue(), None);
    }

    #[test]
    fn test_queue_from_vec() {
        let vec = vec![1, 2, 3];
        let mut q: Queue<i32> = Queue::from(vec);
        assert_eq!(q.dequeue(), Some(1));
        assert_eq!(q.dequeue(), Some(2));
        assert_eq!(q.dequeue(), Some(3));
    }

    #[test]
    fn test_queue_clear() {
        let mut q = Queue::new();
        q.enqueue(1);
        q.enqueue(2);
        q.clear();
        assert!(q.is_empty());
    }
}
