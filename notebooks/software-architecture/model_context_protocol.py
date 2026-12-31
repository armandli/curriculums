# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "MCP: how AI agents talk to the outside world"
# summary = "Follow one request through the Model Context Protocol, version 2026-07-28: see what the host, clients and servers know, break real messages, find out why servers need no memory, and learn what MCP can't do."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Model Context Protocol")

with app.setup:
    import ast
    import base64
    import html
    import json
    import sys
    import types
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    BASE = r"""
    // One meaning per colour, everywhere: blue = the host and what is in it, violet = servers, orange = the user, green = works, red = fails.
    const C = { host: "#3b82c4", server: "#8a5cc2", user: "#d98a1f", good: "#1f9d6b", bad: "#d64545", idle: "#8a8f98" };
    const esc = t => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const el_ = (tag, cls = "", html = "") => { const d = document.createElement(tag); d.className = cls; d.innerHTML = html; return d; };
    const div = (cls, html) => el_("div", cls, html);
    const button = (text, act) => { const b = el_("button", "", text); b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => { names.forEach(n => model.on(`change:${n}`, draw)); draw(); return () => names.forEach(n => model.off(`change:${n}`, draw)); };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    // Buttons of which one is on: [value, text] pairs. Returns the buttons and a function that marks the current one.
    const choice = (list, act) => { const all = list.map(([v, t]) => [v, button(t, () => act(v))]); return [all.map(a => a[1]), now => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now))]; };
    const slider = (label, min, max, step, act) => { const l = el_("label"), i = el_("input"), b = el_("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); l.append(label, i, b); i.addEventListener("input", () => act(+i.value)); return [l, i, b]; };
    const svg = (w, h, inner, wide = w) => `<svg viewBox="0 0 ${w} ${h}" style="width:${wide}px;max-width:100%;display:block">${inner}</svg>`;
    const clip = (t, n) => t.length > n ? t.slice(0, n - 1) + "…" : t;
    // JSON as lines that can be clicked; `about` explains the keys, `show` receives the explanation.
    const lines = (data, about, show) => { const box = div("json"); JSON.stringify(data, null, 2).split("\n").forEach(t => { const key = (t.match(/^ *"([^"]+)":/) || [])[1], b = about[key] ? button("", () => { [...box.children].forEach(c => c.setAttribute("aria-pressed", c === b)); show(`<b>${esc(key)}</b>: ${about[key]}`); }) : div(); b.textContent = t; if (about[key]) b.className = "key"; box.append(b); }); return box; };
    """

    BASE_CSS = """
    .mc { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .mc button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .mc button[aria-pressed=true] { background: #8a8f9840; border-color: currentColor; } .mc button:disabled { opacity: .35; cursor: default; }
    .mc .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; } .mc .gap { width: 10px; }
    .mc label { display: inline-flex; align-items: center; gap: 7px; } .mc label b { min-width: 2.6em; font-variant-numeric: tabular-nums; }
    .mc input[type=range] { accent-color: #6b7280; width: 120px; }
    .mc .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .mc .cols { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-start; }
    .mc h5 { margin: 0 0 4px; font: 600 12px system-ui, sans-serif; color: light-dark(#59606b, #a9b0ba); }
    .mc svg text { font: 12px system-ui, sans-serif; fill: currentColor; } .mc svg .dim { opacity: .65; }
    .mc .json { font: 12px/1.5 ui-monospace, monospace; white-space: pre; overflow-x: auto; border: 1px solid #8a8f9855; border-radius: 8px; padding: 8px; } .mc .json > div { padding: 0 4px; }
    .mc .json .key { font: inherit; display: block; border: 0; border-radius: 4px; padding: 0 4px; text-align: left; white-space: pre; width: 100%; } .mc .json .key:hover, .mc .json .key[aria-pressed=true] { background: #8a8f9833; }
    .mc .half { flex: 1 1 320px; min-width: 0; } .mc .stages { display: flex; flex-wrap: wrap; gap: 5px; margin: 3px 0 9px; } .mc .stage { border: 1.5px solid #8a8f9866; border-radius: 6px; padding: 3px 8px; font-size: 12px; } .mc .stage.ok { border-color: #1f9d6b; } .mc .stage.no { background: #d64545; border-color: #d64545; color: #fff; font-weight: 600; } .mc .stage.off { opacity: .4; }
    .mc .part { cursor: pointer; } .mc .part:focus { outline: none; } .mc .part:focus-visible rect { stroke-width: 4; }
    .mc .seen { max-height: 210px; overflow-y: auto; border: 1px solid #8a8f9855; border-radius: 8px; padding: 6px 10px; line-height: 1.5; } .mc .seen div { border-left: 3px solid; padding-left: 8px; margin: 3px 0; overflow-wrap: anywhere; }
    .mc .card { border: 1px solid #8a8f9855; border-radius: 8px; padding: 8px 10px; margin: 6px 0; display: grid; grid-template-columns: 1fr auto; gap: 4px 12px; align-items: center; } .mc .card p { margin: 0; grid-column: 1 / -1; } .mc .card.ok { border-color: #1f9d6b; } .mc .card.no { border-color: #d64545; }
    .mc textarea { width: 100%; box-sizing: border-box; font: 12px/1.5 ui-monospace, monospace; min-height: 250px; color: inherit; background: none; border: 1px solid #8a8f9888; border-radius: 8px; padding: 8px; }
    .mc .goals { display: grid; gap: 5px; margin: 8px 0; } .mc .goal { padding: 5px 10px; border-radius: 6px; border: 1px solid #8a8f9866; } .mc .goal.ok { border-color: #1f9d6b; background: #1f9d6b26; font-weight: 600; }
    """

    TINY = r'''
    """A small MCP server, client and agent loop for protocol version 2026-07-28. Tools only, to learn from."""

    import base64
    import hashlib
    import hmac
    import inspect
    import json
    import sys
    import time

    VERSION = "2026-07-28"
    META = "io.modelcontextprotocol/"
    TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


    class Refused(Exception):
        """A protocol error: the request itself is wrong."""

        def __init__(self, code, text, data=None):
            super().__init__(text)
            self.error = {"code": code, "message": text} | ({"data": data} if data else {})


    class NeedInput(Exception):
        """A tool has to ask the user something first."""


    class Server:
        def __init__(self, name, secret=b"keep me out of your code"):
            self.name, self.secret, self.tools = name, secret, {}

        def tool(self, function):
            """Offer a function. Its type hints become the schema, its docstring the description."""
            inputs = {
                name: {"type": TYPES[p.annotation]}
                for name, p in inspect.signature(function).parameters.items()
                if name != "ask"  # filled in by the server, not by the model
            }
            schema = {"type": "object", "properties": inputs, "required": list(inputs)}
            card = {"name": function.__name__, "description": function.__doc__, "inputSchema": schema}
            self.tools[function.__name__] = (function, card)
            return function

        def handle(self, message):
            """One request in, one response out. Nothing is remembered in between."""
            reply = {"jsonrpc": "2.0"}
            if isinstance(message, dict) and isinstance(message.get("id"), (str, int)):
                reply["id"] = message["id"]
            try:
                result = self.answer(message)
                result["_meta"] = {META + "serverInfo": {"name": self.name, "version": "1.0"}}
                return reply | {"result": result}
            except Refused as refused:
                return reply | {"error": refused.error}
            except (AttributeError, TypeError):
                return reply | {"error": {"code": -32602, "message": "The parameters have the wrong form"}}

        def answer(self, message):
            proper = isinstance(message, dict) and message.get("jsonrpc") == "2.0"
            if not proper or not isinstance(message.get("id"), (str, int)):
                raise Refused(-32600, "Not a JSON-RPC 2.0 request")
            params = message.get("params", {})
            meta = params.get("_meta", {})
            if META + "protocolVersion" not in meta or META + "clientCapabilities" not in meta:
                raise Refused(-32602, "_meta needs protocolVersion and clientCapabilities")
            if meta[META + "protocolVersion"] != VERSION:
                versions = {"supported": [VERSION], "requested": meta[META + "protocolVersion"]}
                raise Refused(-32022, "Unsupported protocol version", versions)
            fresh = {"resultType": "complete", "ttlMs": 60_000, "cacheScope": "public"}
            match message.get("method"):
                case "server/discover":
                    return fresh | {"supportedVersions": [VERSION], "capabilities": {"tools": {}}}
                case "tools/list":
                    return fresh | {"tools": [card for _, card in self.tools.values()]}
                case "tools/call":
                    return self.call(params, meta[META + "clientCapabilities"])
                case method:
                    raise Refused(-32601, f"Method not found: {method}")

        def call(self, params, capabilities):
            name, arguments = params.get("name"), params.get("arguments", {})
            if name not in self.tools:
                raise Refused(-32602, f"Unknown tool: {name}")
            function, card = self.tools[name]
            job = json.dumps([name, arguments], sort_keys=True)
            answers = self.unseal(params["requestState"], job) if "requestState" in params else {}
            replies = params.get("inputResponses", {})

            def ask(key, question, options):
                """Returns the user's answer, or stops the tool until there is one."""
                if key in replies and replies[key].get("action") != "accept":
                    raise ValueError("The user said no.")
                answer = replies.get(key, {}).get("content", {}).get(key, answers.get(key))
                if answer in options:
                    answers[key] = answer
                    return answer
                form = {"type": "object", "properties": {key: {"type": "string", "enum": options}}}
                form["required"] = [key]
                raise NeedInput(key, {"mode": "form", "message": question, "requestedSchema": form})

            try:
                problem = misfit(arguments, card["inputSchema"])
                if problem:
                    raise ValueError(problem)
                extra = {"ask": ask} if "ask" in inspect.signature(function).parameters else {}
                text, failed = str(function(**arguments, **extra)), False
            except NeedInput as need:
                if "elicitation" not in capabilities:
                    needed = {"requiredCapabilities": {"elicitation": {}}}
                    raise Refused(-32021, "This tool has to ask the user", needed) from None
                key, form = need.args
                return {
                    "resultType": "input_required",
                    "inputRequests": {key: {"method": "elicitation/create", "params": form}},
                    "requestState": self.seal(answers, job),
                }
            except Exception as problem:  # the model can read this, and try again
                text, failed = str(problem), True
            return {"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": failed}

        def sign(self, text, job):
            return hmac.new(self.secret, f"{text}|{job}".encode(), hashlib.sha256).hexdigest()

        def seal(self, answers, job, seconds=300):
            """The server's notes, for the client to carry. Add the user's identity in a real server."""
            notes = json.dumps({"until": int(time.time()) + seconds, "answers": answers})
            text = base64.urlsafe_b64encode(notes.encode()).decode()
            return f"{text}.{self.sign(text, job)}"

        def unseal(self, state, job):
            text, _, signature = str(state).partition(".")
            if not hmac.compare_digest(signature.encode(), self.sign(text, job).encode()):
                raise Refused(-32602, "requestState fails the signature check")
            notes = json.loads(base64.urlsafe_b64decode(text))
            if notes["until"] < time.time():
                raise Refused(-32602, "requestState has expired")
            return notes["answers"]


    def misfit(arguments, schema):
        """What is wrong with the arguments, or None. A real server uses a full JSON Schema checker."""
        for name in schema["required"]:
            if name not in arguments:
                return f"Missing argument: {name}"
        for name, value in arguments.items():
            wanted = schema["properties"].get(name, {}).get("type")
            fits = [t for t, text in TYPES.items() if text == wanted]
            if not fits or type(value) not in fits:
                return f"Argument {name} should be {wanted}" if wanted else f"Unknown argument: {name}"
        return None


    class Client:
        """Talks to one server. `send` carries a request there and brings the response back."""

        def __init__(self, send, ask_user):
            self.send, self.ask_user, self.last_id = send, ask_user, 0

        def request(self, method, **params):
            self.last_id += 1
            params["_meta"] = {
                META + "protocolVersion": VERSION,
                META + "clientInfo": {"name": "tiny", "version": "1.0"},
                META + "clientCapabilities": {"elicitation": {"form": {}}},
            }
            reply = self.send({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})
            if "error" in reply:
                raise RuntimeError(reply["error"]["message"])
            return reply["result"]

        def call(self, name, arguments):
            more = {}
            while True:
                result = self.request("tools/call", name=name, arguments=arguments, **more)
                if result.get("resultType", "complete") == "complete":
                    return result
                asked = result.get("inputRequests", {})
                more = {"inputResponses": {k: self.ask_user(r["params"]) for k, r in asked.items()}}
                if "requestState" in result:
                    more["requestState"] = result["requestState"]


    def run_agent(model, clients, question, approve):
        """The host: the only one who sees the chat, the model and all servers."""
        menu = {}
        for server, client in clients.items():
            for card in client.request("tools/list")["tools"]:
                menu[f"{server}__{card['name']}"] = (client, card)
        tools = [{**card, "name": name} for name, (_, card) in menu.items()]
        chat = [{"role": "user", "text": question}]
        while True:
            step = model(tools, chat)  # either {"text"} or {"tool", "arguments"}
            chat.append({"role": "assistant", **step})
            if "tool" not in step:
                return chat
            client, card = menu[step["tool"]]
            if approve(step):
                result = client.call(card["name"], step["arguments"])
                text, failed = result["content"][0]["text"], result.get("isError", False)
            else:
                text, failed = "The user did not allow this.", True
            chat.append({"role": "tool", "text": text, "failed": failed})


    def serve(server):
        """The stdio transport: one message per line, in on stdin, out on stdout."""
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except ValueError:
                reply = {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Not JSON"}}
            else:
                if isinstance(message, dict) and "id" not in message:
                    continue  # a notification gets no answer
                reply = server.handle(message)
            print(json.dumps(reply), flush=True)
    '''
    TINY = dedent(TINY).strip() + "\n"

    DEMO = r'''
    from tinymcp import Client, Server, run_agent, serve

    library = Server("library")
    calendar = Server("calendar")
    BOOKS = {"The Whale Road": 2, "Whales at Night": 0, "Ink and Tides": 1}
    reserved, events = [], []


    @library.tool
    def search_books(topic: str):
        """Find books about a topic. Returns titles and how many copies are free."""
        hits = [f"{t} ({n} free)" for t, n in BOOKS.items() if topic.lower() in t.lower()]
        return ", ".join(hits) or "no book found"


    @library.tool
    def reserve_book(title: str, ask):
        """Reserve a free copy of a book, by its exact title."""
        if BOOKS.get(title, 0) < 1:
            raise ValueError(f"No free copy of '{title}'")
        branch = ask("branch", "Where do you want to pick it up?", ["North", "Harbour"])
        reserved.append(title)
        return f"Reserved {title}. Pickup: Friday, {branch} branch."


    @calendar.tool
    def add_event(day: str, text: str):
        """Add an event to the user's calendar."""
        events.append((day, text))
        return f"Added on {day}: {text}"


    if __name__ == "__main__":
        serve(library)
    '''
    DEMO = dedent(DEMO).strip() + "\n"

    OFFICIAL = r'''
    from typing import Annotated, Literal

    from mcp.server import MCPServer
    from mcp.server.mcpserver import Elicit, Resolve
    from mcp.server.mcpserver.exceptions import ToolError
    from pydantic import BaseModel

    library = MCPServer("library")
    BOOKS = {"The Whale Road": 2, "Whales at Night": 0}


    class Pickup(BaseModel):
        branch: Literal["North", "Harbour"]


    def ask_branch() -> Elicit[Pickup]:
        return Elicit("Where do you want to pick it up?", Pickup)


    @library.tool()
    def search_books(topic: str) -> str:
        """Find books about a topic. Returns titles and how many copies are free."""
        hits = [f"{t} ({n} free)" for t, n in BOOKS.items() if topic.lower() in t.lower()]
        return ", ".join(hits) or "no book found"


    @library.tool()
    def reserve_book(title: str, pickup: Annotated[Pickup, Resolve(ask_branch)]) -> str:
        """Reserve a free copy of a book, by its exact title."""
        if BOOKS.get(title, 0) < 1:
            raise ToolError(f"No free copy of '{title}'")
        return f"Reserved {title}. Pickup: Friday, {pickup.branch} branch."


    @library.resource("library://hours")
    def hours() -> str:
        """When the library is open."""
        return "Monday to Friday, 9 to 18"


    if __name__ == "__main__":
        library.run()  # stdio; library.run("streamable-http") serves it on the web
    '''
    OFFICIAL = dedent(OFFICIAL).strip() + "\n"

    tinymcp = types.ModuleType("tinymcp")
    exec(compile(TINY, "tinymcp.py", "exec"), tinymcp.__dict__)  # noqa: S102
    sys.modules["tinymcp"] = tinymcp  # so that demo.py can import it

    ABOUT = {
        "jsonrpc": "the version of the message format. Always 2.0.",
        "id": "a number that the client picks. The reply repeats it, so that replies can arrive in any order.",
        "method": "what the server should do.",
        "params": "the details of the request.",
        "name": "which tool (or which program, inside clientInfo and serverInfo).",
        "arguments": "the inputs of the tool. The model wrote them.",
        "_meta": "facts about the conversation itself. Every request carries them, so the server needn't remember.",
        "io.modelcontextprotocol/protocolVersion": "the version of MCP. Required in every request.",
        "io.modelcontextprotocol/clientCapabilities": "what this client can do for the server. Required in every request.",
        "io.modelcontextprotocol/serverInfo": "the server's name, for display. Nobody checks it, so don't trust it.",
        "elicitation": "this client can ask the user a question.",
        "result": "the request was understood. The tool itself may still have failed.",
        "resultType": "“complete”, or “input_required” if the server needs an answer first.",
        "content": "what the model will read: texts, pictures, sounds or links.",
        "isError": "true if the tool failed. The model sees it and can try something else.",
        "tools": "the tool cards.",
        "description": "the text by which the model decides whether to use the tool. The server's author wrote it.",
        "inputSchema": "a JSON Schema: which arguments the tool takes.",
        "required": "the arguments that can't be left out.",
        "ttlMs": "how many milliseconds the client may keep this list before asking again.",
        "cacheScope": "whether this list is the same for everybody (public) or only for this user (private).",
        "inputRequests": "the questions for the user, each with a key.",
        "inputResponses": "the user's answers, under the same keys.",
        "requestState": "the server's own note. The client brings it back unchanged.",
        "requestedSchema": "which answers are allowed. The client can show them as a form.",
        "message": "the text for the reader.",
        "error": "the request itself was wrong. No tool ran.",
        "code": "-32022: unknown version. -32021: the client lacks an ability. -32602: wrong parameters. -32601: no such method. -32600: not a request.",
        "data": "more about the error, for programs.",
        "supported": "the versions that this server speaks. The client can pick one and try again.",
    }
    CLAIMS = [
        [
            "Ask the user a question in the middle of a job",
            True,
            "It replies <code>input_required</code>, and the client calls again with the answer.",
        ],
        [
            "Read your whole chat",
            False,
            "It gets only what the host sends: a tool's name and arguments. The model may copy parts of the chat into those.",
        ],
        ["Send back a picture", True, "Results can hold text, pictures, sound and links."],
        [
            "Pass its result straight to another server in your app",
            False,
            "Servers don't see each other. The host has to carry the result across.",
        ],
        [
            "Tell the client that its list of tools has changed",
            True,
            "If the client has opened <code>subscriptions/listen</code>. The notice says only “changed”, and the client asks again.",
        ],
        [
            "Wake your agent at night because a mail arrived",
            False,
            "Servers never send requests. The Events extension (beta) adds this, for apps that support it.",
        ],
        [
            "Recognise you because you use the same connection",
            False,
            "Every request stands alone. What must be remembered needs a name or number that the client sends along.",
        ],
        [
            "Make the model use its tool",
            False,
            "It can only write a good description. The model chooses, and the host may refuse.",
        ],
        [
            "Prove that its tool descriptions are true",
            False,
            "They are just text. Clients must treat hints from unknown servers as untrusted.",
        ],
        [
            "Stop a web page from tricking the model with hidden instructions",
            False,
            "The protocol only carries the text. Limiting the damage is the host's job.",
        ],
    ]


@app.function(hide_code=True)
def proof(steps, height=190):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def fresh():
    """The two servers, with full shelves and an empty calendar."""
    demo = types.ModuleType("demo")
    exec(compile(DEMO, "demo.py", "exec"), demo.__dict__)  # noqa: S102
    return demo


@app.function(hide_code=True)
def scripted_model(tools, chat):
    """Stands in for the language model: it reads the same input, and follows a fixed script."""
    done = [m for m in chat if m["role"] == "tool"]
    if not done:
        return {"tool": "library__search_books", "arguments": {"topic": "whale"}}
    if len(done) == 1:
        return {"tool": "library__reserve_book", "arguments": {"title": "The Whale Road"}}
    if len(done) == 2:
        return {
            "tool": "calendar__add_event",
            "arguments": {"day": "Friday", "text": "Pick up The Whale Road"},
        }
    return {"text": "Done! The Whale Road is reserved, and Friday's pickup is in your calendar."}


@app.function(hide_code=True)
def record_run():
    """Runs the real host, clients and servers, and notes down who told whom what."""
    demo, events = fresh(), []

    def note(source, target, label, text):
        events.append(
            [
                source,
                target,
                label,
                text if isinstance(text, str) else json.dumps(text, ensure_ascii=False),
            ]
        )

    def wire(name, server):
        def send(message):
            params = {k: v for k, v in message["params"].items() if k != "_meta"}
            note(
                "client " + name,
                "server " + name,
                message["method"],
                {"id": message["id"], **params},
            )
            reply = server.handle(message)
            result = {
                k: v
                for k, v in reply["result"].items()
                if k not in ("_meta", "ttlMs", "cacheScope")
            }
            label = "a question back" if result["resultType"] == "input_required" else "result"
            note("server " + name, "client " + name, label, {"id": reply["id"], **result})
            return reply

        return send

    def ask_user(form):
        note("host", "user", "a form", form["message"])
        note("user", "host", "answer", "North")
        return {"action": "accept", "content": {"branch": "North"}}

    def approve(step):
        if "search" not in step["tool"]:
            note(
                "host",
                "user",
                "allowed?",
                f"May I use {step['tool']} with {json.dumps(step['arguments'])}?",
            )
            note("user", "host", "yes", "Yes.")
        return True

    def model(tools, chat):
        note(
            "host",
            "model",
            "tools + chat",
            f"{len(tools)} tool cards: {', '.join(t['name'] for t in tools)}. Chat so far: {len(chat)} entries.",
        )
        step = scripted_model(tools, chat)
        note("model", "host", "use a tool" if "tool" in step else "answer", step.get("text", step))
        return step

    clients = {
        n: tinymcp.Client(wire(n, getattr(demo, n)), ask_user) for n in ("library", "calendar")
    }
    question = "Reserve a whale book for me, and put the pickup in my calendar."
    note("user", "host", "question", question)
    chat = tinymcp.run_agent(model, clients, question, approve)
    note("host", "user", "answer", chat[-1]["text"])
    return events


@app.class_definition(hide_code=True)
class Follow(anywidget.AnyWidget):
    """Follow one request through the whole system. Click a part to see what it knows."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const E = model.get("events"), root = div("mc"), bar = div("bar"), say = div("say"), pic = div(), seen = div("seen"); let t = 1, pick = "server library", timer = 0, frame = 0;
      const P = { user: [58, 190, 96, 44, "You", C.user], host: [320, 185, 280, 200, "Host", C.host], model: [320, 28, 130, 38, "Language model", C.host], "client library": [385, 150, 112, 40, "Client 1", C.host], "client calendar": [385, 245, 112, 40, "Client 2", C.host], "server library": [615, 150, 124, 50, "Library server", C.server], "server calendar": [615, 245, 124, 50, "Calendar server", C.server] };
      const inside = { user: "Asks, allows and answers.", host: "The app: keeps the chat, talks to the model, asks for permission.", model: "Reads tool cards and the chat, and writes the next step. It sends nothing itself.", "client library": "One per server: numbers requests, adds _meta, matches replies.", "client calendar": "One per server: numbers requests, adds _meta, matches replies.", "server library": "Checks each request, runs the tool, forgets.", "server calendar": "Checks each request, runs the tool, forgets." };
      const back = button("‹ Back", () => go(t - 1)), next = button("Next ›", () => go(t + 1)), play = button("▶ Play", () => { if (timer) return stop(); if (t >= E.length) t = 0; play.textContent = "❚❚ Pause"; const f = () => { go(t + 1, true); if (t >= E.length) stop(); }; f(); if (t < E.length) timer = setInterval(f, 1500); }), [sl, si, sb] = slider("Message", 1, E.length, 1, v => go(v));
      const stop = () => { clearInterval(timer); timer = 0; play.textContent = "▶ Play"; }, go = (v, keep) => { if (!keep) stop(); t = Math.max(1, Math.min(E.length, v)); draw(); };
      say.style.minHeight = "4.6em"; bar.append(back, next, play, sl); root.append(bar, say, pic, seen); el.append(root);
      const edge = (p, q) => { const dx = q[0] - p[0], dy = q[1] - p[1], s = Math.min(p[2] / 2 / Math.max(1e-6, Math.abs(dx)), p[3] / 2 / Math.max(1e-6, Math.abs(dy))); return [p[0] + dx * s, p[1] + dy * s]; };
      const draw = () => { cancelAnimationFrame(frame); si.value = t; sb.textContent = `${t}/${E.length}`; back.disabled = t <= 1; next.disabled = t >= E.length; const [a, b, label, text] = E[t - 1], from = P[a], to = P[b], col = a === "user" ? C.user : a.startsWith("server") ? C.server : C.host;
        say.innerHTML = `<b>${from[4]} → ${to[4]}: ${esc(label)}.</b> ${esc(clip(text, 260))}`;
        const box = ([k, [x, y, w, h, name, c]]) => `<g class="part" data-k="${k}" tabindex="0" role="button" aria-label="${name}"><rect x="${x - w / 2}" y="${y - h / 2}" width="${w}" height="${h}" rx="9" fill="${c}" fill-opacity="${k === pick ? .38 : .13}" stroke="${c}" stroke-width="${k === pick ? 3 : 1.5}"/><text x="${k === "host" ? 250 : x}" y="${k === "host" ? y : y + 4}" text-anchor="middle" font-weight="600">${name}</text>${k === "host" ? `<text class="dim" x="250" y="${y + 17}" text-anchor="middle">keeps the chat</text>` : ""}</g>`;
        const wire = (a, b) => { const p = edge(P[a], P[b]), q = edge(P[b], P[a]); return `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}" stroke="#8a8f98" stroke-width="1.5"/>`; };
        pic.innerHTML = svg(690, 300, wire("user", "host") + wire("model", "host") + wire("client library", "server library") + wire("client calendar", "server calendar") + `<text class="dim" x="507" y="201" text-anchor="middle">MCP</text>` + Object.entries(P).map(box).join("") + `<circle class="dot" r="9" fill="${col}" stroke="#fff" stroke-width="2"/>`, 690);
        pic.querySelectorAll(".part").forEach(g => { const f = () => { pick = g.dataset.k; draw(); }; g.addEventListener("click", f); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); f(); } }); });
        const dot = pic.querySelector(".dot"), t0 = performance.now(), A = edge(from, to), B = edge(to, from), move = now => { const u = Math.min(1, (now - t0) / 700), v = u * u * (3 - 2 * u); dot.setAttribute("cx", A[0] + (B[0] - A[0]) * v); dot.setAttribute("cy", A[1] + (B[1] - A[1]) * v); if (u < 1) frame = requestAnimationFrame(move); }; move(t0); frame = requestAnimationFrame(move);
        const sees = E.slice(0, t).filter(e => pick === "host" ? true : e[0] === pick || e[1] === pick); root.dataset.sees = sees.length;
        seen.innerHTML = `<b>${P[pick][4]}</b>: ${inside[pick]} <b>Seen so far: ${sees.length} of ${t} messages.</b>` + sees.map(e => `<div style="border-color:${P[e[0]][5]}">${P[e[0]][4]} → ${P[e[1]][4]}: ${esc(clip(e[3], 170))}</div>`).join(""); seen.scrollTop = seen.scrollHeight; };
      draw(); return () => { stop(); cancelAnimationFrame(frame); };
    } };
    """
    )
    _css = BASE_CSS
    events = traitlets.List().tag(sync=True)

    def __init__(self):
        super().__init__(events=record_run())


@app.function(hide_code=True)
def build_request(call, version, may_ask):
    """The message for the lab."""
    calls = {
        "list": ("tools/list", {}),
        "search": ("tools/call", {"name": "search_books", "arguments": {"topic": "whale"}}),
        "reserve": (
            "tools/call",
            {"name": "reserve_book", "arguments": {"title": "The Whale Road"}},
        ),
        "missing": ("tools/call", {"name": "search_books", "arguments": {}}),
        "unknown": ("tools/call", {"name": "fly_to_moon", "arguments": {}}),
        "method": ("tools/delete", {}),
    }
    method, params = calls[call]
    meta = {tinymcp.META + "clientCapabilities": {"elicitation": {"form": {}}} if may_ask else {}}
    if version != "none":
        meta = {tinymcp.META + "protocolVersion": version, **meta}
    return {"jsonrpc": "2.0", "id": 7, "method": method, "params": {**params, "_meta": meta}}


@app.function(hide_code=True)
def wire_format(message, transport):
    """What really travels: one line in a pipe, or an HTTP request."""
    body = json.dumps(message)
    if transport == "pipe":
        return body + "\n"
    version = message["params"]["_meta"].get(tinymcp.META + "protocolVersion")
    head = ["POST /mcp HTTP/1.1", "Host: library.example", "Content-Type: application/json"]
    head += ["Accept: application/json, text/event-stream"]
    head += [f"MCP-Protocol-Version: {version}"] if version else []
    head += [f"Mcp-Method: {message['method']}"]
    head += [f"Mcp-Name: {message['params']['name']}"] if "name" in message["params"] else []
    return "\n".join([*head, "", body])


@app.function(hide_code=True)
def stopped_at(reply):
    """Which of the server's six stages ended the request (6 = it went through)."""
    if "error" in reply:
        code, text = reply["error"]["code"], reply["error"]["message"]
        return {-32600: 0, -32022: 1, -32601: 2, -32021: 5}.get(code, 1 if "_meta" in text else 3)
    return 4 if reply["result"].get("isError") else 6


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """Change a request, and read the server's real reply."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const about = model.get("about"), root = div("mc"), b1 = div("bar"), b2 = div("bar"), b3 = div("bar"), say = div("say"), cols = div("cols"), L = div("half"), R = div("half"), set = k => v => save(model, { [k]: v });
      const [c1, m1] = choice([["list", "list the tools"], ["search", "search"], ["reserve", "reserve"], ["missing", "search, but forget the topic"], ["unknown", "a tool that doesn't exist"], ["method", "a method that doesn't exist"]], set("call")), [c2, m2] = choice([["2026-07-28", "2026-07-28"], ["2025-11-25", "2025-11-25"], ["none", "left out"]], set("version")), [c3, m3] = choice([[true, "can ask the user"], [false, "can't"]], set("may_ask")), [c4, m4] = choice([["pipe", "a pipe (stdio)"], ["http", "HTTP"]], set("transport"));
      b1.append("Request:", ...c1); b2.append("Version:", ...c2, div("gap"), "Client:", ...c3); b3.append("Travels through", ...c4); cols.append(L, R); root.append(b1, b2, b3, say, cols); el.append(root);
      const show = html => { say.innerHTML = html; }, stage = (names, stop) => { const d = div("stages"); names.forEach((n, i) => d.append(div("stage " + (i < stop ? "ok" : i === stop ? "no" : "off"), n))); return d; };
      const draw = () => { const D = model.get("data"); m1(model.get("call")); m2(model.get("version")); m3(model.get("may_ask")); m4(model.get("transport")); show(D.say);
        const raw = div("json"); raw.textContent = D.wire; L.replaceChildren(el_("h5", "", "Inside the client"), stage(["give it a number", "add _meta", "frame it", "send"], 4), el_("h5", "", "The request: click a line"), lines(D.request, about, show), el_("h5", "", model.get("transport") === "pipe" ? "On the wire: one line of text" : "On the wire: the headers repeat the key facts"), raw); L.lastChild.previousSibling.style.marginTop = "8px";
        R.replaceChildren(el_("h5", "", "Inside the server"), stage(["read", "check _meta", "find method", "find tool", "check arguments", "run the tool"], D.stop), el_("h5", "", "The reply: click a line" + (D.status ? `. HTTP status ${D.status}` : "")), lines(D.reply, about, show)); root.dataset.stop = D.stop; };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    call = traitlets.Unicode("search").tag(sync=True)
    version = traitlets.Unicode("2026-07-28").tag(sync=True)
    may_ask = traitlets.Bool(True).tag(sync=True)
    transport = traitlets.Unicode("pipe").tag(sync=True)
    about = traitlets.Dict(ABOUT).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self):
        super().__init__()
        self.refresh()

    @traitlets.observe("call", "version", "may_ask", "transport")
    def refresh(self, _change=None):
        request = build_request(self.call, self.version, self.may_ask)
        reply = fresh().library.handle(request)
        stop = stopped_at(reply)
        if stop == 6:
            asks = reply["result"]["resultType"] == "input_required"
            say = (
                "<b>Not finished:</b> the server needs the user first. Section 3 shows what happens next."
                if asks
                else "<b>It worked.</b> The reply has the same id as the request."
            )
        elif stop == 4:
            say = "<b>A tool error</b> (isError): a normal result that the model reads, so that it can try again."
        else:
            say = f"<b>A protocol error</b> ({reply['error']['code']}): the request itself was wrong, so no tool ran."
        code = reply.get("error", {}).get("code")
        bad = code in (-32022, -32021) or stop == 1
        status = (
            "" if self.transport == "pipe" else "404" if code == -32601 else "400" if bad else "200"
        )
        self.data = {
            "request": request,
            "reply": reply,
            "wire": wire_format(request, self.transport),
            "stop": stop,
            "status": status,
            "say": say,
        }


@app.class_definition(hide_code=True)
class Copies(anywidget.AnyWidget):
    """Several copies of one server behind a door that sends each message to any of them."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const S = { mode: "old", r: 3, home: -1, at: -1, log: [] }, root = div("mc"), bar = div("bar"), bar2 = div("bar"), say = div("say"), pic = div(); let frame = 0;
      const reset = () => { S.home = -1; S.at = -1; S.log = []; draw(); }, [ms, mark] = choice([["old", "2025: a session"], ["new", "2026: no memory"]], v => { S.mode = v; reset(); }), [rl, ri, rb] = slider("Copies", 1, 6, 1, v => { S.r = v; reset(); });
      const one = () => { const k = Math.floor(Math.random() * S.r), first = S.home < 0; if (first) S.home = k; S.at = k; S.log.push(S.mode === "new" || k === S.home); };
      bar.append(...ms, rl); bar2.append(button("Send the next message", () => { one(); draw(true); }), button("Send 20", () => { for (let i = 0; i < 20; i++) one(); draw(true); }), button("Start again", reset)); root.append(bar, bar2, say, pic); el.append(root);
      const draw = moved => { cancelAnimationFrame(frame); mark(S.mode); ri.value = S.r; rb.textContent = S.r; const ok = S.log.filter(Boolean).length, n = S.log.length, last = S.log[n - 1], Y = i => 120 + (i - (S.r - 1) / 2) * 38; root.dataset.ok = `${ok}/${n}`;
        say.innerHTML = !n ? (S.mode === "old" ? "The first message opens a session. The copy that gets it writes it down." : "Each message brings everything the server has to know.") : `<b>${ok} of ${n} messages answered.</b> ` + (S.mode === "new" ? "Any copy will do." : last ? n === 1 ? "This copy now remembers the session." : "This copy knows the session." : "This copy has never heard of the session.");
        const col = last === false ? C.bad : C.host; pic.innerHTML = svg(620, 250, `<rect x="10" y="98" width="90" height="44" rx="9" fill="${C.host}" fill-opacity=".15" stroke="${C.host}" stroke-width="1.5"/><text x="55" y="124" text-anchor="middle" font-weight="600">Client</text><rect x="205" y="98" width="96" height="44" rx="9" fill="none" stroke="#8a8f98" stroke-width="1.5"/><text x="253" y="117" text-anchor="middle" font-weight="600">Front door</text><text class="dim" x="253" y="133" text-anchor="middle">picks any</text><line x1="100" y1="120" x2="205" y2="120" stroke="#8a8f98"/>` + Array.from({ length: S.r }, (_, i) => { const here = i === S.at, home = S.mode === "old" && i === S.home; return `<line x1="301" y1="120" x2="410" y2="${Y(i)}" stroke="${here ? col : "#8a8f98"}" stroke-width="${here ? 3 : 1}"/><rect x="410" y="${Y(i) - 15}" width="100" height="30" rx="8" fill="${here && last === false ? C.bad : C.server}" fill-opacity="${here ? .4 : .13}" stroke="${here && last === false ? C.bad : C.server}" stroke-width="1.5"/><text x="460" y="${Y(i) + 4}" text-anchor="middle">copy ${i + 1}</text>${home ? `<text x="518" y="${Y(i) + 4}">has the session</text>` : ""}`; }).join("") + (n ? `<circle class="dot" r="8" fill="${col}" stroke="#fff" stroke-width="2"/>` : ""), 620);
        const bars = div("bar"); S.log.slice(-60).forEach(v => { const d = el_("span"); d.style.cssText = `width:9px;height:18px;border-radius:2px;background:${v ? C.good : C.bad}`; bars.append(d); }); bars.style.gap = "3px"; bars.style.minHeight = "18px"; pic.append(bars);
        const dot = pic.querySelector(".dot"); if (!dot) return; const pts = [[100, 120], [253, 120], [410, Y(S.at)]], t0 = performance.now(), step = now => { const u = moved ? Math.min(1, (now - t0) / 600) * 2 : 2, i = Math.min(1, Math.floor(u)), f = u - i; dot.setAttribute("cx", pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f); dot.setAttribute("cy", pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f); if (u < 2) frame = requestAnimationFrame(step); }; step(t0); if (moved) frame = requestAnimationFrame(step); };
      draw(); return () => cancelAnimationFrame(frame);
    } };
    """
    )
    _css = BASE_CSS


@app.function(hide_code=True)
def carry_note(change):
    """Reserve a book in two requests. In between, the client carries the server's note, and may change it."""
    first, second = fresh(), fresh()  # two copies of the server, which share only the secret
    request = build_request("reserve", tinymcp.VERSION, True)
    asked = first.library.handle(request)["result"]
    state = asked["requestState"]
    if change == "late":
        job = json.dumps(["reserve_book", {"title": "The Whale Road"}], sort_keys=True)
        state = first.library.seal({}, job, seconds=-60)
    text, _, signature = state.partition(".")
    notes = json.loads(base64.urlsafe_b64decode(text))
    if change == "forge":
        notes["until"] += 10**7
        state = base64.urlsafe_b64encode(json.dumps(notes).encode()).decode() + "." + signature
    if change == "secret":
        second.library.secret = b"another secret"
    retry = json.loads(json.dumps(request))
    retry["id"] = 8
    if change == "title":
        retry["params"]["arguments"]["title"] = "Ink and Tides"
    action = (
        {"action": "decline"}
        if change == "no"
        else {"action": "accept", "content": {"branch": "North"}}
    )
    retry["params"] |= {"inputResponses": {"branch": action}, "requestState": state}
    return asked, notes, retry, second.library.handle(retry)


@app.class_definition(hide_code=True)
class Budget(anywidget.AnyWidget):
    """What the model reads on every call: all tool cards, or a list of names and a search tool."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const S = { N: 120, d: 500, u: 3, search: false }, root = div("mc"), bar = div("bar"), bar2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div(), W = 200000, s0 = 500, c = 15;
      const mk = (k, t, a, b, st) => { const [l, i, o] = slider(t, a, b, st, v => { S[k] = v; draw(); }); return [l, () => { i.value = S[k]; o.textContent = S[k]; }]; }, ks = [mk("N", "Tools connected", 5, 300, 5), mk("d", "Tokens per tool card", 50, 1000, 50), mk("u", "Tools this job needs", 1, 20, 1)], [m, mark] = choice([[false, "Show all cards"], [true, "Names and a search tool"]], v => { S.search = v; draw(); });
      bar.append(...m); bar2.append(...ks.map(k => k[0])); cols.append(L, R); root.append(bar, bar2, say, cols); el.append(root); const f = v => v >= 1000 ? `${(v / 1000).toFixed(v < 1e4 ? 1 : 0)}k` : `${v}`;
      const draw = () => { ks.forEach(k => k[1]()); mark(S.search); S.u = Math.min(S.u, S.N); const all = S.N * S.d, found = s0 + S.N * c + S.u * S.d, now = S.search ? found : all, even = S.d > c ? (s0 + S.u * S.d) / (S.d - c) : Infinity; root.dataset.now = now; root.dataset.even = even.toFixed(1);
        say.innerHTML = `<b>${f(now)} tokens of tools in every model call: ${(100 * now / W).toFixed(1)}% of a 200k window.</b> ` + (all > found ? `Searching is lighter here (${f(found)} against ${f(all)}), but costs an extra model call.` : `Showing all cards is lighter here (${f(all)} against ${f(found)}), and needs no search.`);
        const per = 20, tiles = Array.from({ length: S.N }, (_, i) => { const full = !S.search || i < S.u, x = i % per * 15, y = Math.floor(i / per) * 15; return `<rect x="${x}" y="${full ? y : y + 5}" width="12" height="${full ? 12 : 3}" rx="2" fill="${C.server}" opacity="${full ? .9 : .5}"/>`; }).join("");
        L.innerHTML = `<h5>Each square: a full card. Each dash: only a name</h5>` + svg(300, 226, tiles, 320);
        const X = v => 36 + v / 300 * 250, top = Math.max(W * .1, 300 * S.d), Y = v => 180 - v / top * 160, F = n => s0 + n * c + Math.min(S.u, n) * S.d; R.innerHTML = `<h5>Tokens per model call, by number of tools</h5>` + svg(300, 214, `<line x1="36" y1="180" x2="286" y2="180" stroke="#8a8f98"/>` + [0, .5, 1].map(k => `<text class="dim" x="31" y="${Y(top * k) + 4}" text-anchor="end">${f(Math.round(top * k))}</text>`).join("") + [5, 100, 200, 300].map(v => `<text class="dim" x="${X(v)}" y="196" text-anchor="middle">${v}</text>`).join("") + `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(300)}" y2="${Y(300 * S.d)}" stroke="${C.server}" stroke-width="${S.search ? 1.5 : 3.5}"/><line x1="${X(S.u)}" y1="${Y(F(S.u))}" x2="${X(300)}" y2="${Y(F(300))}" stroke="${C.host}" stroke-width="${S.search ? 3.5 : 1.5}"/><circle cx="${X(S.N)}" cy="${Y(now)}" r="6" fill="${S.search ? C.host : C.server}" stroke="#fff" stroke-width="2"/><rect x="44" y="12" width="10" height="10" fill="${C.server}"/><text x="58" y="21">all cards</text><rect x="118" y="12" width="10" height="10" fill="${C.host}"/><text x="132" y="21">search</text>`, 320); };
      draw();
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Lost(anywidget.AnyWidget):
    """Cut one of the two arrows. The client can't tell which."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const S = { cut: "reply", retry: true, key: false }, root = div("mc"), bar = div("bar"), bar2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div("half");
      const [a, m1] = choice([["none", "nothing"], ["request", "the request"], ["reply", "the reply"]], v => { S.cut = v; draw(); }), [b, m2] = choice([[true, "try again"], [false, "give up"]], v => { S.retry = v; draw(); }), [c, m3] = choice([[false, "no"], [true, "yes"]], v => { S.key = v; draw(); });
      bar.append("The network loses", ...a, div("gap"), "After silence:", ...b); bar2.append("The tool knows an order number:", ...c); cols.append(L, R); root.append(bar, bar2, say, cols); el.append(root);
      const draw = () => { m1(S.cut); m2(S.retry); m3(S.key); let y = 34, books = 0, out = ""; const heard = [];
        const arrow = (right, text, lost, col) => { const [x1, x2] = right ? [60, lost ? 170 : 290] : [290, lost ? 180 : 60]; out += `<line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${lost ? C.bad : col}" stroke-width="2.5"/><text x="${lost ? x2 + (right ? 12 : -12) : x2 + (right ? -8 : 8)}" y="${y + 4.5}" text-anchor="middle" style="fill:${lost ? C.bad : col};font-weight:700">${lost ? "✕" : right ? "▶" : "◀"}</text><text x="${right ? 66 : 284}" y="${y - 6}" text-anchor="${right ? "start" : "end"}">${text}</text>`; y += 32; };
        const attempt = cut => { arrow(true, S.key ? "reserve, order 41" : "reserve", cut === "request", C.host); let answered = false; if (cut !== "request") { if (!(S.key && books)) books++; out += `<text x="300" y="${y - 28}">📕 × ${books}</text>`; arrow(false, "done", cut === "reply", C.server); answered = cut !== "reply"; } heard.push(answered ? "“done”" : "silence"); return answered; };
        if (!attempt(S.cut) && S.retry) attempt("none"); const good = books === 1; root.dataset.books = books;
        L.innerHTML = `<h5>Client on the left, library on the right</h5>` + svg(350, 180, `<line x1="58" y1="10" x2="58" y2="172" stroke="${C.host}" stroke-width="2"/><line x1="292" y1="10" x2="292" y2="172" stroke="${C.server}" stroke-width="2"/>` + out, 380);
        say.innerHTML = `<b style="color:${good ? C.good : C.bad}">${books} book${books === 1 ? "" : "s"} reserved.</b> ` + (good ? S.key ? "The library recognises order 41, so a repeat does no harm." : S.cut === "none" ? "Nothing was lost. Now lose something." : "Right this time. Now lose the other arrow, and keep your rule." : books ? "The first request had already worked." : "The request never arrived, and nobody tried again.");
        R.innerHTML = `<h5>All that the client hears</h5><div class="seen" style="border-color:${C.host}">${heard.map((h, i) => `${i + 1}. ${h}`).join("<br>")}</div>`; };
      draw();
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Claims(anywidget.AnyWidget):
    """Which of these can an MCP server do?"""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const list = model.get("claims"), root = div("mc"), say = div("say"), said = {}; root.append(say); el.append(root);
      list.forEach(([text, can, why], i) => { const card = div("card"), t = div("", text), bar = div("bar"), p = el_("p"); bar.style.margin = 0; const answer = v => { said[i] = v === can; card.className = "card " + (said[i] ? "ok" : "no"); [y, n].forEach(b => { b.disabled = true; }); p.innerHTML = `<b style="color:${said[i] ? C.good : C.bad}">${said[i] ? "Right" : "Not quite"}: ${can ? "it can" : "it can't"}.</b> ${why}`; card.append(p); count(); }, y = button("can", () => answer(true)), n = button("can't", () => answer(false)); bar.append(y, n); card.append(t, bar); root.append(card); });
      const count = () => { const k = Object.keys(said).length, r = Object.values(said).filter(Boolean).length; root.dataset.right = `${r}/${k}`; say.innerHTML = k ? `<b>${r} of ${k} right.</b> ${k === list.length ? "The can'ts share a reason: a server only answers, and only the host sees everything." : `${list.length - k} to go.`}` : "Decide for each: can a server do this with the core protocol alone?"; }; say.style.minHeight = "1.5em"; count();
    } };
    """
    )
    _css = BASE_CSS
    claims = traitlets.List(CLAIMS).tag(sync=True)


@app.function(hide_code=True)
def goals_met(message, reply):
    """Which of the console's four goals this exchange reaches."""
    result, error = reply.get("result", {}), reply.get("error")
    called = isinstance(message, dict) and message.get("method") == "tools/call"
    return [
        "tools" in result,
        error is not None and error["code"] != -32700,
        bool(result.get("isError")),
        called
        and result.get("isError") is False
        and "inputResponses" in message["params"]
        and message["params"]["name"] == "reserve_book",
    ]


@app.class_definition(hide_code=True)
class Console(anywidget.AnyWidget):
    """Write messages to the library server by hand."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("mc"), bar = div("bar"), say = div("say"), cols = div("cols"), L = div("half"), R = div("half"), G = div("goals"), area = el_("textarea"); area.spellcheck = false; area.setAttribute("aria-label", "Your message"); area.value = model.get("start"); let n = 0;
      const retry = button("Start the second message for me", () => { try { const m = JSON.parse(model.get("sent")), r = model.get("reply").result; m.id = m.id + 1; m.params.inputResponses = Object.fromEntries(Object.keys(r.inputRequests).map(k => [k, { action: "accept", content: { [k]: "???" } }])); m.params.requestState = r.requestState; area.value = JSON.stringify(m, null, 2); retry.disabled = true; } catch { } });
      bar.append(button("Send", () => save(model, { sent: area.value, count: ++n })), retry, button("Reset the text", () => { area.value = model.get("start"); })); L.append(el_("h5", "", "Your message"), area); cols.append(L, R); root.append(bar, say, cols, G); el.append(root);
      const draw = () => { const r = model.get("reply"), met = model.get("met"), asks = r.result && r.result.resultType === "input_required"; retry.disabled = !asks; R.replaceChildren(el_("h5", "", "The server's reply"), lines(r, model.get("about"), h => { say.innerHTML = h; })); say.innerHTML = model.get("say");
        G.replaceChildren(...model.get("goals").map((t, i) => el_("div", "goal" + (met[i] ? " ok" : ""), (met[i] ? "✓ " : "○ ") + t))); };
      return listen(model, ["reply", "met", "say"], draw);
    } };
    """
    )
    _css = BASE_CSS
    start = traitlets.Unicode().tag(sync=True)
    sent = traitlets.Unicode().tag(sync=True)
    count = traitlets.Int(0).tag(sync=True)
    reply = traitlets.Dict().tag(sync=True)
    met = traitlets.List([False] * 4).tag(sync=True)
    say = traitlets.Unicode().tag(sync=True)
    about = traitlets.Dict(ABOUT).tag(sync=True)
    goals = traitlets.List(
        [
            "Get the list of tools",
            "Get a protocol error",
            "Get a tool error (isError is true) that a model could repair",
            "Reserve The Whale Road: two messages, with your own choice of branch",
        ]
    ).tag(sync=True)

    def __init__(self):
        super().__init__()
        self.server = fresh().library
        first = build_request("search", tinymcp.VERSION, True)
        self.start = json.dumps(first, indent=2)
        self.reply = self.server.handle(first)
        self.say = "This message was already answered. Change it, and press Send."

    @traitlets.observe("count")
    def refresh(self, _change=None):
        try:
            message = json.loads(self.sent)
        except ValueError as problem:
            self.say = f"<b>This isn't valid JSON:</b> {html.escape(str(problem))}"
            self.reply = {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Not JSON"}}
            return
        reply = self.server.handle(message)
        new = goals_met(message, reply)
        self.say = (
            "<b>A protocol error:</b> the request is wrong."
            if "error" in reply
            else "<b>A question back.</b> Answer it with a second message."
            if reply["result"]["resultType"] == "input_required"
            else "<b>A result.</b>"
        )
        met = [a or b for a, b in zip(self.met, new, strict=True)]
        if all(met):
            self.say += " <b>All four goals reached: you speak MCP.</b>"
        self.reply, self.met = reply, met


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {}, 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "your code":
            return None
        steps += 1
        if steps > limit:
            raise RuntimeError("stopped: endless loop?")
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "your code", "exec"), scope)  # noqa: S102
        if name not in scope:
            raise NameError(f"please define a function called {name}")
        answers = []
        for args in calls:
            steps = 0
            answers.append(scope[name](*args))
        return answers
    finally:
        sys.settrace(previous)


@app.function(hide_code=True)
def part(name, *methods):
    """The source of a function or class of tinymcp.py, or of some methods of the class."""
    lines, tree = TINY.split("\n"), ast.parse(TINY)
    node = next(n for n in tree.body if getattr(n, "name", "") == name)
    nodes = [m for m in node.body if getattr(m, "name", "") in methods] or [node]
    return "\n\n".join(dedent("\n".join(lines[n.lineno - 1 : n.end_lineno])) for n in nodes)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # MCP: how AI agents talk to the outside world

    The **Model Context Protocol** (MCP) is a common plug between AI apps and the programs that help them. This lesson follows one request through it, message by message, in the newest version, **2026-07-28**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Host, clients<br/>and servers"] -->|"what do they<br/>say?"| B["2. The<br/>message"]
        B -->|"each one explains<br/>itself, so"| C["3. Servers need<br/>no memory"]
        C -->|"who writes<br/>the messages?"| D["4. The<br/>agent"]
        D -->|"so who is<br/>in charge?"| E["5. What MCP<br/>can't do"]
    """)
    return


@app.cell(hide_code=True)
def _():
    shelf = mo.ui.multiselect(["whale", "tide", "ink"], value=["whale", "tide"], label="topics")
    copies_free = mo.ui.slider(0, 5, value=2, label="copies", show_value=True)
    return copies_free, shelf


@app.cell(hide_code=True)
def _(copies_free, shelf):
    _data = json.dumps(
        {
            "title": "The Whale Road",
            "copies": copies_free.value,
            "topics": shelf.value,
            "open": copies_free.value > 0,
        },
        indent=2,
    )
    mo.accordion(
        {
            "Optional refresher: JSON": mo.vstack(
                [
                    mo.md(
                        'JSON writes data as text: `{"name": value}` for things with named parts, `[a, b]` for lists, plus texts, numbers, `true` and `false`. A **JSON Schema** is JSON that describes which JSON is allowed.'
                    ),
                    mo.hstack([shelf, copies_free], justify="start", gap=2, wrap=True),
                    mo.md(f"```json\n{_data}\n```"),
                ]
            ),
            "Optional refresher: clients, servers and HTTP": mo.vstack(
                [
                    mo.mermaid("""
                    graph LR
                        C["client: asks"] -->|request| S["server: waits, then answers"] -->|response| C
                    """),
                    mo.md(
                        "HTTP is the way browsers ask web servers. A request has **headers** (short facts such as the address) and a body; the response starts with a status such as 200 (fine), 400 (bad request) or 404 (not found)."
                    ),
                ]
            ),
            "Optional refresher: language models and tokens": mo.md(
                "A language model reads text and writes text, in pieces called **tokens** (a short word or part of a word). It remembers nothing between calls, so the app sends it everything again each time, up to a limit: the **context window**."
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Host, clients and servers

    You ask: *“Reserve a whale book for me, and put the pickup in my calendar.”* **Step through the messages, and click the boxes to see what each one knows.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Follow())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The **host** is the app, such as Claude Code or VS Code. It holds one **client** per **server**, and only the lines to the servers are MCP: the model never touches the protocol, and the library never learns that a calendar exists.

    | Offered by | What | Who decides to use it |
    | :--- | :--- | :--- |
    | server | **tools**: actions, such as `reserve_book` | the model |
    | server | **resources**: things to read, such as `library://hours` | the app |
    | server | **prompts**: ready-made instructions | the user |
    | client | **elicitation**: asking the user a question | the server asks, the user may refuse |

    Clients could once lend out their model (*sampling*) and list the user's folders (*roots*). Both, and the *logging* feature, are now [marked for removal](https://modelcontextprotocol.io/specification/2026-07-28/deprecated).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. The message

    Every message is JSON, in a format called **JSON-RPC 2.0**. **Click the lines to see what they mean, then break the request**, and watch where the server stops.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lab())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    These replies come from a real server that runs in this page. There are only three kinds of message: a **request** (has an `id`), a **response** (the same `id`), and a **notification** (no `id`, no answer).

    | | stdio | Streamable HTTP |
    | :--- | :--- | :--- |
    | **Where is the server?** | a program that the host starts | anywhere on the web |
    | **One message is** | one line of text | one POST request |
    | **Progress reports come** | on the same pipe | in the open reply (a stream) |
    | **To cancel** | send `notifications/cancelled` | close the reply |
    | **Who may call?** | whoever can start the program | whoever has an access token (OAuth) |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Servers need no memory

    Every request repeats the version and the client's abilities. In the 2025 versions, both were agreed once, in a session. **Send some messages in each mode**, with several copies of the server sharing the work.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Copies())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: random copies break sessions.** One of $r$ copies holds the session in its own memory, and each of $k$ later messages reaches a random copy."
            ),
            proof(
                [
                    (
                        r"P(\text{one message finds it}) = \frac{1}{r}",
                        "Only one of the r copies knows the session.",
                    ),
                    (
                        r"P(\text{all } k \text{ find it}) = \left(\frac{1}{r}\right)^{k}",
                        "The choices are independent.",
                    ),
                    (
                        r"\text{reply} = f(\text{message}, \text{shared data})",
                        "Without memory: nothing else can matter.",
                    ),
                    (
                        r"\text{copy}_i = f = \text{copy}_j",
                        "All copies run the same program, so they reply alike.",
                    ),
                    (
                        r"P(\text{all } k \text{ are answered}) = 1",
                        "Whatever copy each message reaches.",
                    ),
                ]
            ),
            mo.md("""
    Real servers avoided this by sending each client to the same copy, or by storing sessions in a shared place. Both cost something, and now neither is needed.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Asking a question without remembering it

    The library must ask *which branch?*, and then forgets you. So it hands the client a note, `requestState`, to bring back with the answer, perhaps to another copy. **Try to cheat with the note.**
    """)
    return


@app.cell(hide_code=True)
def _():
    cheat = mo.ui.radio(
        {
            "bring it back unchanged": "honest",
            "give it more time": "forge",
            "use it for another book": "title",
            "come back after it has expired": "late",
            "the user says no": "no",
            "the other copy has another secret": "secret",
        },
        value="bring it back unchanged",
    )
    return (cheat,)


@app.cell(hide_code=True)
def _(cheat):
    _asked, _notes, _retry, _reply = carry_note(cheat.value)
    _question = _asked["inputRequests"]["branch"]["params"]["message"]
    _shown = dict(_retry["params"])
    del _shown["_meta"]
    _shown["requestState"] = _shown["requestState"][:28] + "…"
    _error = _reply.get("error")
    _good = not _error and not _reply["result"]["isError"]
    _text = _error["message"] if _error else _reply["result"]["content"][0]["text"]
    _code = lambda data: mo.md(f"```json\n{json.dumps(data, indent=2, ensure_ascii=False)}\n```")
    mo.vstack(
        [
            mo.hstack(
                [
                    cheat,
                    mo.vstack(
                        [
                            mo.md(f"**Copy 1 asks:** “{_question}”<br>**Its note says:**"),
                            _code(_notes),
                        ]
                    ),
                ],
                justify="start",
                gap=3,
                wrap=True,
            ),
            mo.md("**The client calls again, and reaches copy 2** (new `id`, same tool):"),
            _code(_shown),
            mo.callout(mo.md(f"**Copy 2 replies:** {_text}"), kind="success" if _good else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The note ends with a **signature** (HMAC), which only somebody with the server's secret can compute. It is signed, not hidden: anyone can read it, so nothing secret belongs in it.

    | | Until 2025-11-25 | Since 2026-07-28 |
    | :--- | :--- | :--- |
    | **Start** | `initialize`, then a session | just send a request; `server/discover` is optional |
    | **Ask the user** | the server sends its own request | reply `input_required`, client calls again |
    | **News, such as new tools** | an extra open connection | the client opens `subscriptions/listen` |
    | **Lists of tools** | asked again and again | carry `ttlMs`: how long they stay fresh |

    Old and new don't understand each other, unless [one side speaks both](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Your turn: call again

    This client ignores questions. While the result is `input_required`, it must call again with `inputResponses` (one answer per question, from `ask_user`) and the `requestState`, if there was one. **Repair it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def call(send, ask_user, params):
                # send(params) returns the server's result
                # ask_user(question) returns the user's answer
                result = send(params)
                return result
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    # Each case: the rounds of questions that the server asks, and whether it hands out notes.
    _cases = [
        ([], True),
        ([["branch"]], True),
        ([["branch", "day"]], True),
        ([["branch"], ["day"]], True),
        ([["branch"]], False),
    ]
    _wrong = []

    def _server(rounds, notes):
        _problems, _turn = [], [0]
        _wrong.append(_problems)

        def send(params):
            k = _turn[0]
            _turn[0] += 1
            if params.get("name") != "reserve_book":
                _problems.append("The second call must repeat the tool's `name` and `arguments`.")
            if 0 < k <= len(rounds):
                wanted = {q: f"answer to {q}?" for q in rounds[k - 1]}
                if params.get("inputResponses") != wanted:
                    _problems.append(
                        f"Expected `inputResponses` = `{wanted}`, but got `{params.get('inputResponses')}`."
                    )
                if notes and params.get("requestState") != f"note {k}":
                    _problems.append(
                        f"The server's latest note was `note {k}`, but you brought `{params.get('requestState')}`."
                    )
                if not notes and "requestState" in params:
                    _problems.append("There was no note, so don't send a `requestState`.")
            if k < len(rounds):
                asked = {q: {"method": "elicitation/create", "params": f"{q}?"} for q in rounds[k]}
                return {"resultType": "input_required", "inputRequests": asked} | (
                    {"requestState": f"note {k + 1}"} if notes else {}
                )
            return {"resultType": "complete", "content": "reserved"}

        _params = {"name": "reserve_book", "arguments": {"title": "The Whale Road"}}
        return (
            send,
            lambda question: (
                f"answer to {question if isinstance(question, str) else question['params']}"
            ),
            _params,
        )

    try:
        _answers = run_reader_code(editor.value, "call", [_server(*c) for c in _cases])
        _text, _kind = (
            "**All 5 cases are right.** Your client can now talk with servers that ask.",
            "success",
        )
        for (_rounds, _notes), _got, _problems in zip(_cases, _answers, _wrong, strict=True):
            if _problems or not isinstance(_got, dict) or _got.get("resultType") != "complete":
                _what = (
                    _problems[0]
                    if _problems
                    else "You returned a question instead of the final result."
                )
                _asks = (
                    f"{len(_rounds)} round{'s' if len(_rounds) > 1 else ''} of questions: {_rounds}"
                    if _rounds
                    else "no question"
                )
                _text, _kind = f"**Not yet.** With {_asks}. {_what}", "warn"
                break
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    ```python
    def call(send, ask_user, params):
        result = send(params)
        while result["resultType"] == "input_required":
            questions = result.get("inputRequests", {})
            answers = {key: ask_user(q["params"]) for key, q in questions.items()}
            again = {**params, "inputResponses": answers}
            if "requestState" in result:
                again["requestState"] = result["requestState"]
            result = send(again)
        return result
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. The agent never speaks MCP

    A model only reads and writes text, so the host translates in both directions ([Build a coding agent](coding_agent_architecture.html) shows the rest of a host). **Follow one tool from left to right:**
    """)
    return


@app.cell(hide_code=True)
def _():
    _card = fresh().library.tools["search_books"][1]
    _step = scripted_model([], [])
    _request = build_request("search", tinymcp.VERSION, True)
    _result = fresh().library.handle(_request)["result"]["content"]
    del _request["params"]["_meta"]
    _code = lambda data, note: mo.vstack(
        [mo.md(note), mo.md(f"```json\n{json.dumps(data, indent=2)}\n```")]
    )
    mo.ui.tabs(
        {
            "Server → host": _code(_card, "**MCP.** A tool card, from `tools/list`:"),
            "Host → model": _code(
                {
                    "name": "library__search_books",
                    "description": _card["description"],
                    "input_schema": _card["inputSchema"],
                },
                "**Not MCP.** The same card in the format of the model's maker. The host adds the server's name, because two servers may both have a `search`:",
            ),
            "Model → host": _code(
                _step,
                "**Not MCP.** The model writes which tool it wants. Nothing has happened yet:",
            ),
            "Host → server": _code(
                _request,
                "**MCP.** The host checks permission, then its client sends the request (`_meta` left out here):",
            ),
            "And back": _code(
                _result, "**MCP.** This text joins the chat, and the model reads everything again:"
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The host sends all this again on *every* model call, so many connected tools crowd out the work. **Connect more tools, then switch to a search tool**, which shows only names until the model asks for a card.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Budget())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: when searching is lighter.** There are $N$ tools with cards of $d$ tokens. A name costs $c < d$, the search tool $s$, and the job needs $u$ cards."
            ),
            proof(
                [
                    (r"A = N d", "All cards, in every model call."),
                    (
                        r"B = s + N c + u d",
                        "The search tool, all names, and the cards found (at most).",
                    ),
                    (r"B < A \iff s + u d < N d - N c", "Move the names to the other side."),
                    (
                        r"B < A \iff N > \frac{s + u d}{d - c}",
                        "Divide by d − c, which is positive.",
                    ),
                ]
            ),
            mo.md("""
    The widget assumes $s$ = 500 and $c$ = 15. MCP doesn't say what a host should do here; its [guide](https://modelcontextprotocol.io/docs/2026-07-28/develop/clients/client-best-practices) suggests searching once cards fill 1% to 5% of the window.

    The same guide has a second idea: let the model write a small program that calls many tools, so that only the final result returns to the chat.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. What MCP can't do

    The host is in charge, and a server only answers. **Decide for each claim whether a server can do it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Claims())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### One thing that no protocol can promise

    You reserve a book, and hear nothing. Did it work? **Lose one of the two arrows, and find a rule for the client that is always right.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lost())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: without help from the tool, no rule is always right.** The rule sees only what the client hears. We want exactly one reservation."
            ),
            proof(
                [
                    (
                        r"\text{request lost} \;\Rightarrow\; \text{client hears silence}",
                        "No book is reserved.",
                    ),
                    (
                        r"\text{reply lost} \;\Rightarrow\; \text{client hears silence}",
                        "One book is reserved.",
                    ),
                    (
                        r"\text{action} = \text{rule}(\text{silence})",
                        "The same input, so the same action in both cases.",
                    ),
                    (
                        r"\text{try again} \;\Rightarrow\; 2 \text{ books}",
                        "Wrong if the reply was lost.",
                    ),
                    (
                        r"\text{give up} \;\Rightarrow\; 0 \text{ books}",
                        "Wrong if the request was lost. There is no third action.",
                    ),
                ]
            ),
            mo.md("""
    The way out needs the tool itself: with an order number, it can recognise a repeat. MCP lets a tool *hint* that repeating is harmless (`idempotentHint`), but nobody checks that the hint is true.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Missing from MCP | Who has to solve it |
    | :--- | :--- |
    | Protection from lies in tool cards and tricks in results | the host: ask the user, limit what is connected |
    | Choosing the right tool, or few enough tools | the host and the model |
    | Joining tools: “for each result, do this” | the model, step by step, or a program it writes |
    | Undoing an action, or doing it exactly once | each tool |
    | Jobs that take hours | the [Tasks](https://modelcontextprotocol.io/extensions/tasks/overview) extension |
    | Waking an agent when something happens | the [Events](https://modelcontextprotocol.io/extensions/events/overview) extension (beta) |

    Extensions work only if both sides support them. The specification itself says that MCP [“cannot enforce”](https://modelcontextprotocol.io/specification/2026-07-28) its security principles; a local server is simply a program running on your computer.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: be the client

    Now write the messages yourself. **Reach all four goals** with the library server.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Console())
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hints": mo.md("""
    1. The method is `tools/list`. It needs no `name` or `arguments`, but still `_meta`.
    2. Section 2 has many ways to go wrong: another version, or a tool that doesn't exist.
    3. The tool exists, but can't do what you ask: leave out the topic, or reserve *Whales at Night*.
    4. Call `reserve_book` with a `title`. Then start the second message with the button, and replace `???` with `North` or `Harbour`.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Read the code

    Everything above ran on `tinymcp.py`: a server, a client and an agent loop in 216 lines of plain Python. For real work, use an [official SDK](https://modelcontextprotocol.io/docs/2026-07-28/sdk), which adds HTTP, access tokens, resources and more.
    """)
    return


@app.cell(hide_code=True)
def _():
    _code = lambda text: mo.md(f"```python\n{text}\n```")
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "The library": _code(DEMO.strip()),
                    "The server": _code(part("Server", "handle", "answer")),
                    "Asking the user": _code(part("Server", "seal", "unseal")),
                    "The client": _code(part("Client")),
                    "The agent": _code(part("run_agent")),
                    "Official SDK": mo.vstack(
                        [
                            mo.md(
                                "The same library with the official Python SDK (tested with `mcp` 2.4.1; it can't run in this page):"
                            ),
                            _code(OFFICIAL.strip()),
                        ]
                    ),
                }
            ),
            mo.hstack(
                [
                    mo.download(TINY.encode(), filename="tinymcp.py", label="tinymcp.py"),
                    mo.download(DEMO.encode(), filename="demo.py", label="demo.py"),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
    ## Check yourself

    Drag each job to the one who does it.
    """),
            mo.ui.anywidget(
                MatchingWidget(
                    question="Who does it?",
                    left=[
                        "keeps the whole chat",
                        "numbers requests and adds _meta",
                        "checks the arguments and runs the tool",
                        "picks a tool from the cards",
                        "carries the server's memory between two calls",
                    ],
                    right=["the model", "the server", "the host", "requestState", "a client"],
                    correct_matches={0: 2, 1: 4, 2: 1, 3: 0, 4: 3},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how access tokens are obtained (OAuth), writing extensions, and talking to servers of older versions.

    **Sources:** the [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) and its [list of changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog), the [host guide](https://modelcontextprotocol.io/docs/2026-07-28/develop/clients/client-best-practices), and the [Python SDK](https://py.sdk.modelcontextprotocol.io/). The books, and the token counts in section 4, are invented.
    """)
    return


if __name__ == "__main__":
    app.run()
