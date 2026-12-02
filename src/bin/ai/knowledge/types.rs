//! Shared knowledge categories.
use serde::{Deserialize, Serialize};

/// All valid knowledge categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    // Guidelines (agent behavior rules)
    SafetyRules,
    UserPreference,
    Preference,
    CodingGuideline,
    BestPractice,
    CommonSense,
    SelfNote,

    // Knowledge (project facts, user memories)
    UserMemory,
    ProjectInfo,
    Architecture,
    DecisionLog,

    // Internal / system
    ToolCache,
    ProjectWriteback,

    // User memos (quick notes, screenshots, reminders)
    Memo,

    // Fallback for unknown categories
    #[serde(other)]
    Other,
}

impl Category {
    /// Parse from string (case-insensitive)
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "safety_rules" => Self::SafetyRules,
            "user_preference" => Self::UserPreference,
            "preference" => Self::Preference,
            "coding_guideline" => Self::CodingGuideline,
            "best_practice" => Self::BestPractice,
            "common_sense" => Self::CommonSense,
            "self_note" => Self::SelfNote,
            "user_memory" => Self::UserMemory,
            "project_info" => Self::ProjectInfo,
            "architecture" => Self::Architecture,
            "decision_log" => Self::DecisionLog,
            "tool_cache" => Self::ToolCache,
            "project_writeback" => Self::ProjectWriteback,
            "memo" => Self::Memo,
            // Legacy/compatibility: the reflection/writeback modules write the
            // category string "project_memory", which is semantically the same
            // as ProjectWriteback.
            "project_memory" => Self::ProjectWriteback,
            _ => Self::Other,
        }
    }

    /// Whether this is a durable guidance category.
    ///
    /// Note: `SelfNote` is deliberately absent from this allowlist.
    /// A self_note is the LLM's in-session self-reflection (written by the
    /// reflection background / hidden_meta paths) and carries session lineage.
    /// Entries are still persisted to jsonl and can be queried on demand through
    /// tools such as `knowledge_search`.
    pub fn is_guideline(&self) -> bool {
        matches!(
            self,
            Self::SafetyRules
                | Self::UserPreference
                | Self::Preference
                | Self::CodingGuideline
                | Self::BestPractice
                | Self::CommonSense
        )
    }

    /// Convert to string for serialization
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SafetyRules => "safety_rules",
            Self::UserPreference => "user_preference",
            Self::Preference => "preference",
            Self::CodingGuideline => "coding_guideline",
            Self::BestPractice => "best_practice",
            Self::CommonSense => "common_sense",
            Self::SelfNote => "self_note",
            Self::UserMemory => "user_memory",
            Self::ProjectInfo => "project_info",
            Self::Architecture => "architecture",
            Self::DecisionLog => "decision_log",
            Self::ToolCache => "tool_cache",
            Self::ProjectWriteback => "project_writeback",
            Self::Memo => "memo",
            Self::Other => "other",
        }
    }
}

impl std::fmt::Display for Category {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}
