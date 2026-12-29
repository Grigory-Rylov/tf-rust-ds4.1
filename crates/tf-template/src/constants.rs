//! Exact byte constants generated from `zig/src/families/deepseek_v41/serve/template.zig`.

pub const BOS: &[u8] = b"<\xef\xbd\x9cbegin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
pub const EOS: &[u8] = b"<\xef\xbd\x9cend\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
pub const THINK_OPEN: &[u8] = b"<think>";
pub const THINK_END: &[u8] = b"</think>";
pub const SYSTEM: &[u8] = b"<\xef\xbd\x9cSystem\xef\xbd\x9c>";
pub const USER: &[u8] = b"<\xef\xbd\x9cUser\xef\xbd\x9c>";
pub const ASSISTANT: &[u8] = b"<\xef\xbd\x9cAssistant\xef\xbd\x9c>";
pub const REMINDER: &[u8] = b"<\xef\xbd\x9clatest_reminder\xef\xbd\x9c>";
pub const DSML: &[u8] = b"\xef\xbd\x9cDSML\xef\xbd\x9c";
pub const IMAGE: &[u8] = b"<\xef\xbd\x9cdeepseek_image\xef\xbd\x9c>";
pub const IMAGE_ESCAPED: &[u8] = b"<\xe2\x80\x8b\xef\xbd\x9cdeepseek_image\xef\xbd\x9c>";
pub const CALLS_OPEN: &[u8] = b"<\xef\xbd\x9cDSML\xef\xbd\x9c calls>";
pub const CALLS_CLOSE: &[u8] = b"</\xef\xbd\x9cDSML\xef\xbd\x9c calls>";
pub const TOOLS_HEAD: &[u8] = b"## Tools\x0a\x0aYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<\xef\xbd\x9cDSML\xef\xbd\x9c calls>\" block like the following:\x0a\x0a<\xef\xbd\x9cDSML\xef\xbd\x9c calls>\x0a<\xef\xbd\x9cDSML\xef\xbd\x9c invoke name=\"$TOOL_NAME\">\x0a<\xef\xbd\x9cDSML\xef\xbd\x9c parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\xef\xbd\x9cDSML\xef\xbd\x9c parameter>\x0a...\x0a</\xef\xbd\x9cDSML\xef\xbd\x9c invoke>\x0a<\xef\xbd\x9cDSML\xef\xbd\x9c invoke name=\"$TOOL_NAME2\">\x0a...\x0a</\xef\xbd\x9cDSML\xef\xbd\x9c invoke>\x0a</\xef\xbd\x9cDSML\xef\xbd\x9c calls>\x0a\x0aString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\x0a\x0aIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\x0a\x0aOtherwise, output directly after </think> with tool calls or final response.\x0a\x0a### Available Tool Schemas\x0a\x0a";
pub const TOOLS_TAIL: &[u8] = b"\x0a\x0aYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\x0a";
pub const GROUNDING_TOKENS: &[&[u8]] = &[
    b"<\xef\xbd\x9c/polygon\xef\xbd\x9c>",
    b"<\xef\xbd\x9cpolygon\xef\xbd\x9c>",
    b"<\xef\xbd\x9c/point\xef\xbd\x9c>",
    b"<\xef\xbd\x9cpoint\xef\xbd\x9c>",
    b"<\xef\xbd\x9c/box\xef\xbd\x9c>",
    b"<\xef\xbd\x9cbox\xef\xbd\x9c>",
    b"<\xef\xbd\x9c/ref\xef\xbd\x9c>",
    b"<\xef\xbd\x9cref\xef\xbd\x9c>",
];
pub const GENERATION_THINKING: &[u8] = b"<\xef\xbd\x9cAssistant\xef\xbd\x9c><think>";
pub const GENERATION_CHAT: &[u8] = b"<\xef\xbd\x9cAssistant\xef\xbd\x9c></think>";
