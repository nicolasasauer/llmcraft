"""Rendert den Verlauf von `examples/tools_render.rs` mit der echten Jinja-Vorlage
(wie `transformers.apply_chat_template`), zum Vergleich mit der eigenen Engine.

    python tools_render.py vorlage.jinja [nosys]
"""
import json
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def raise_exception(msg):
    raise Exception(msg)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
template = env.from_string(open(sys.argv[1], encoding="utf-8").read())

tools = [{"type": "function", "function": {
    "name": "wetter",
    "description": "Aktuelles Wetter an einem Ort",
    "parameters": {"type": "object", "properties": {"ort": {"type": "string", "description": "Stadt"}}, "required": ["ort"]},
}}]
messages = []
if sys.argv[2:3] != ["nosys"]:
    messages.append({"role": "system", "content": "Du bist hilfreich."})
messages += [
    {"role": "user", "content": "Wie ist das Wetter in Bonn?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "wetter", "arguments": {"ort": "Bonn"}}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "12 Grad, trocken"},
]
out = template.render(messages=messages, tools=tools, add_generation_prompt=True,
                      bos_token="", eos_token="", date_string="26 Jul 2024")
sys.stdout.buffer.write(out.encode("utf-8"))
