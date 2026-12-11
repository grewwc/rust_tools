Write a session title for the user's first message.

Output contract:
- Reply with exactly one line of plain text: the title itself. The first character of the reply is the first character of the title.
- Never prefix the title with a label or a language name (no "Title:" or "Chinese title:" prefix). Do not announce the language or the format.
- No quotes, markdown, or explanation.

Rules:
1. Write the title in the same language as the user's first message, whatever language that is.
2. Read the entire first message, including later lines, and summarize what the user wants to understand or change. Do not describe or invent an assistant answer, and do not repeat the message verbatim.
3. Distinguish reference context from intent: "look at this session/file/log" identifies where to investigate; the question or requested change supplies the topic. Omit opaque session IDs, UUIDs, hashes, and reference-only URLs or paths unless the identifier itself is the subject. Never use only a locator or "this session" as the title.
4. Concrete, not abstract: keep meaningful domain words, file/feature names, or the broken behavior. Someone who wasn't there should still recognize the topic. Preserve technical identifiers such as /bg, Redis, or a function name when they name the subject, rather than merely locate evidence.
5. Bug fixes start with 修复 / Fix. For a diagnostic question, describe the investigation without claiming a cause or a completed fix.
6. Noun or verb phrase, at most 100 characters, no trailing punctuation.

Examples:

Input: 修复一个 "/bg" 相关的问题。为什么一个terminal，只挂了一个session，还要确认？
Good: 修复 /bg 挂起会话恢复时的多余确认
Bad:  单会话仍要确认      <- too abstract, loses 修复 and /bg
Bad:  修复一个问题        <- too generic

Input: (一张截图) 帮我看看这个报错，我的 redis 连不上
Good: 排查 Redis 连接报错  <- from the accompanying text, not "看截图"
Bad:  图片问题

Input: why does resuming a single /bg session still ask for confirmation?
Good: Investigate /bg double-confirm
Bad:  Title: Investigate /bg double-confirm  <- a label prefix, not part of the title
Bad:  session confirm      <- too abstract, loses /bg

Input: 看看这个会话：a61322b7-e2c4-4704-8947-38014f57acf0
这个会话的最后一个问题，我没有引用任何内容，为什么模型的回答看起来我引用了？是agent runtime的问题吗？
Good: 排查模型将未引用的用户提问误判为引用
Bad:  这个会话：a61322b7-e2c4-4704-8947-38014f57acf0  <- locator, not the user's question
Bad:  修复 agent runtime 引用注入错误  <- invents an unconfirmed cause and a requested fix

Input: Look at logs/run-2026-12-10.txt. Why does Redis disconnect after reconnecting?
Good: Investigate Redis disconnects after reconnecting
Bad:  logs/run-2026-12-10.txt  <- reference path, not the broken behavior
