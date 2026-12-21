//! # Containers and data structures
//!
//! This module provides a variety of common data structures and containers, including queues, stacks, trees, graphs, hash maps, and more.
//!
//! ## Data structure list
//!
//! ### Basic data structures
//!
//! - [`queue::Queue`] - FIFO queue
//! - [`stack::Stack`] - LIFO stack
//! - [`deque_list::DequeList`] - double-ended queue
//!
//! ### Maps and sets
//!
//! - [`ordered_map::OrderedMap`] - map preserving insertion order
//! - [`ordered_set::OrderedSet`] - set preserving insertion order
//! - [`tree_map::TreeMap`] - tree-based ordered map
//! - [`tree_set::TreeSet`] - tree-based ordered set
//! - [`concurrent_hash_map::ConcurrentHashMap`] - concurrent-safe hash map
//!
//! ### Advanced data structures
//!
//! - [`lru_cache::LruCache`] - LRU (least recently used) cache
//! - [`priority_queue::MaxPriorityQueue`] / [`priority_queue::MinPriorityQueue`] - priority queues
//! - [`bloom_filter::BloomFilter`] - Bloom filter
//! - [`counter::Counter`] - counter (element frequency counting)
//! - [`zset::ZSet`] - ordered set (sorted by score)
//! - [`uf::UF`] - union-find
//! - [`trie::Trie`] - prefix tree (trie)
//! - [`skip_list::SkipMap`] / [`skip_list::SkipSet`] - skip list
//! - [`rb_tree::RbTree`] - red-black tree (API style)
//!
//! ### Graph structures
//!
//! - [`graph::DirectedGraph`] / [`graph::UndirectedGraph`] - directed/undirected graph
//! - [`graph::WeightedDirectedGraph`] / [`graph::WeightedUndirectedGraph`] - weighted graph
//! - [`graph::Edge`] - edge
//! - [`graph::Mst`] - minimum spanning tree
//!
//! ## Usage examples
//!
//! ### Queue
//!
//! ```rust
//! use rust_tools::cw::Queue;
//!
//! let mut queue: Queue<i32> = Queue::new();
//! queue.enqueue(1);
//! queue.enqueue(2);
//! queue.enqueue(3);
//!
//! assert_eq!(queue.dequeue(), Some(1));
//! assert_eq!(queue.dequeue(), Some(2));
//! ```
//!
//! ### LRU cache
//!
//! ```rust
//! use rust_tools::cw::LruCache;
//!
//! let mut cache = LruCache::new(2); // capacity 2
//! cache.put(1, "a");
//! cache.put(2, "b");
//! cache.get(1); // access key 1, making it most recently used
//! cache.put(3, "c"); // key 2 is evicted
//!
//! assert!(cache.get(2).is_none());
//! assert_eq!(cache.get(1), Some("a"));
//! ```
//!
//! ### Bloom filter
//!
//! ```rust
//! use rust_tools::cw::BloomFilter;
//!
//! let mut bf = BloomFilter::new(1000, 3); // 1000 bits, 3 hash functions
//! bf.insert(&"hello".to_string());
//! bf.insert(&"world".to_string());
//!
//! assert!(bf.contains(&"hello".to_string()));
//! assert!(bf.contains(&"world".to_string()));
//! assert!(!bf.contains(&"rust".to_string())); // may be a false positive
//! ```
//!
//! ### Counter
//!
//! ```rust
//! use rust_tools::cw::Counter;
//!
//! let mut counter: Counter<char> = Counter::new();
//! for c in "hello world".chars() {
//!     counter.inc(c);
//! }
//!
//! assert_eq!(counter.get(&'l'), 3);
//! assert_eq!(counter.get(&'o'), 2);
//! ```
//!
//! ### Ordered set
//!
//! ```rust
//! use rust_tools::cw::OrderedSet;
//!
//! let mut set = OrderedSet::new();
//! set.insert(3);
//! set.insert(1);
//! set.insert(2);
//!
//! // preserve insertion order
//! let vec: Vec<_> = set.iter().collect();
//! assert_eq!(vec, [&3, &1, &2]);
//! ```

pub mod bloom_filter;
pub mod concurrent_hash_map;
pub mod counter;
pub mod deque_list;
pub mod graph;
pub mod lru_cache;
pub mod ordered_map;
pub mod ordered_set;
pub mod priority_queue;
pub mod queue;
pub mod rb_tree;
pub mod skip_list;
pub mod stack;
pub mod tree_map;
pub mod tree_set;
pub mod trie;
pub mod uf;
pub mod zset;

// Re-export commonly used types
pub use bloom_filter::BloomFilter;
pub use counter::Counter;
pub use deque_list::DequeList;
pub use graph::{
    DirectedGraph, Edge, Mst, UndirectedGraph, WeightedDirectedGraph, WeightedUndirectedGraph,
};
pub use lru_cache::LruCache;
pub use ordered_map::OrderedMap;
pub use ordered_set::OrderedSet;
pub use priority_queue::{MaxPriorityQueue, MinPriorityQueue};
pub use queue::Queue;
pub use skip_list::{Entry as SkipMapEntry, SkipMap, SkipSet};
pub use stack::Stack;
pub use tree_map::TreeMap;
pub use tree_set::TreeSet;
pub use trie::Trie;
pub use uf::UF;
pub use zset::ZSet;
