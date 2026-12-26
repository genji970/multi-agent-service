import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Orbit,
  ArrowUpRight,
  Plus,
  Check,
  Clock3,
  Square,
  Download,
  RefreshCw,
  LogOut,
  Layers,
  KeyRound,
} from "lucide-react";
import "./style.css";

type Item = { id: string; goal: string; status: string };
type Step = {
  title: string;
  role: string;
  after: number[];
  output: string;
  tools?: { name: string; success: boolean }[];
  status: string;
  tokens: number;
};
type Run = Item & {
  nodes: Step[];
  tokens: number;
  model: string;
  mode: string;
  error: string;
  result: string;
  review?: { feedback: string };
};
const labels: Record<string, string> = {
  queued: "Queued",
  running: "Running",
  done: "Complete",
  cancelled: "Canceled",
  failed: "Failed",
  interrupted: "Interrupted",
  needs_review: "Needs review",
};
const busy = (s: string) => ["queued", "running"].includes(s);

function App() {
  const [token, setToken] = useState(""),
    [locked, setLocked] = useState(true);
  const [goal, setGoal] = useState(""),
    [key, setKey] = useState(""),
    [model, setModel] = useState("");
  const [live, setLive] = useState(false),
    [endpoint, setEndpoint] = useState(""),
    [local, setLocal] = useState(false);
  const [runs, setRuns] = useState<Item[]>([]),
    [id, select] = useState("");
  const [run, setRun] = useState<Run>(),
    [error, fail] = useState(""),
    [sending, setSending] = useState(false);
  async function api(path = "", body?: object) {
    const res = await fetch("/api/runs" + path, {
      method: body ? "POST" : "GET",
      headers: {
        Authorization: "Bearer " + token,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const msg = await res.json().catch(() => ({}));
      throw Error(
        typeof msg.detail === "string"
          ? msg.detail
          : "Could not process the request. Check your input.",
      );
    }
    return res.json();
  }
  async function login() {
    try {
      const info = await api();
      setRuns(info.runs);
      setEndpoint(info.endpoint);
      setLocal(info.provider === "local");
      setModel(info.model);
      setLocked(false);
      fail("");
    } catch (e) {
      fail(String(e));
    }
  }
  useEffect(() => {
    if (locked) return;
    let active = true,
      timer: number;
    setRun(undefined);
    fail("");
    async function poll() {
      try {
        const [list, item] = await Promise.all([
          api(),
          id ? api("/" + id) : undefined,
        ]);
        if (!active) return;
        setRuns(list.runs);
        setRun(item);
        if (
          list.runs.some((r: Item) => busy(r.status)) ||
          (item && busy(item.status))
        )
          timer = window.setTimeout(poll, 850);
      } catch (e) {
        if (active) {
          fail(String(e));
          timer = window.setTimeout(poll, 4000);
        }
      }
    }
    poll();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [id, locked]);
  async function launch() {
    setSending(true);
    fail("");
    try {
      const item = await api("", {
        goal,
        mode: live ? "live" : "demo",
        model,
        key: live && !local ? key : "",
      });
      setKey("");
      setGoal("");
      select(item.id);
    } catch (e) {
      fail(String(e));
    } finally {
      setSending(false);
    }
  }
  function download(r: Run) {
    const url = URL.createObjectURL(
      new Blob([r.result], { type: "text/plain;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "orbit-" + r.id.slice(0, 8) + ".txt";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  const logo = (
    <div className="brand">
      <Orbit /> Orbit
    </div>
  );
  if (locked)
    return (
      <div className="login">
        <form
          className="card"
          onSubmit={(e) => {
            e.preventDefault();
            login();
          }}
        >
          {logo}
          <h2>Agent workspace</h2>
          <p>Enter the APP_TOKEN configured on your server.</p>
          <input
            type="password"
            placeholder="Access token"
            aria-label="Access token"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            required
          />
          <button className="primary">
            Open workspace <ArrowUpRight />
          </button>
          <strong>{error}</strong>
        </form>
      </div>
    );
  return (
    <div className="shell">
      <aside>
        {logo}
        <button
          className="new"
          onClick={() => {
            select("");
            fail("");
            setGoal("");
          }}
        >
          <Plus />
          New run
        </button>
        <small>Recent runs</small>
        <nav>
          {runs.map((r) => (
            <button
              key={r.id}
              className={id === r.id ? "selected" : ""}
              onClick={() => select(r.id)}
            >
              <i className={r.status} />
              <span>{r.goal}</span>
            </button>
          ))}
        </nav>
        <button onClick={() => location.reload()}>
          <LogOut />
          Lock
        </button>
      </aside>
      <main>
        <header>
          <Layers />
          Workspace <b>/</b> {id ? "Run details" : "New run"}
        </header>
        <section>
          <strong role="alert">{error}</strong>
          {!id ? (
            <>
              <small>ORBIT / MULTI-AGENT</small>
              <h1>What would you like to work on?</h1>
              <p>
                Orbit plans the work, assigns tasks to agents, and reviews the
                final answer.
              </p>
              <div className="card">
                <textarea
                  aria-label="Goal"
                  maxLength={6000}
                  placeholder="Describe your goal and the format you want for the result."
                  value={goal}
                  onChange={(e) => setGoal(e.target.value)}
                />
                <div className="row">
                  <div className="tabs">
                    {["Demo", "Live model"].map((label, i) => (
                      <button
                        key={label}
                        className={live === !!i ? "active" : ""}
                        onClick={() => setLive(!!i)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    className="primary"
                    onClick={launch}
                    disabled={!goal.trim() || sending}
                  >
                    Run <ArrowUpRight />
                  </button>
                </div>
                {live ? (
                  <>
                    <p>
                      <KeyRound /> API endpoint · {endpoint}
                    </p>
                    <input
                      aria-label="Model"
                      value={model}
                      readOnly
                    />
                    {local ? (
                      <p>Local inference via SGLang</p>
                    ) : (
                      <>
                      <input
                        type="password"
                        autoComplete="off"
                        placeholder="API key for this run (leave blank to use the server key)"
                        aria-label="API key"
                        value={key}
                        onChange={(e) => setKey(e.target.value)}
                      />
                      <p>
                        Each run can make several billable model calls. Workers may
                        send data from enabled MCP tools to the model.
                      </p>
                      </>
                    )}
                  </>
                ) : (
                  <p>
                    Preview the workflow without an API key. Demo mode uses
                    sample results.
                  </p>
                )}
              </div>
              <div className="examples">
                {[
                  "Create a four-week product launch plan",
                  "Draft an agenda and questions for a team retrospective",
                ].map((q) => (
                  <button key={q} onClick={() => setGoal(q)}>
                    {q}
                    <ArrowUpRight />
                  </button>
                ))}
              </div>
            </>
          ) : (
            run && (
              <>
                <div className="row">
                  <small>
                    {labels[run.status]} · {run.model} ·{" "}
                    {run.tokens.toLocaleString()} tokens
                  </small>
                  {busy(run.status) ? (
                    <button
                      onClick={() =>
                        api("/" + id + "/cancel", {})
                          .then(setRun)
                          .catch((e) => fail(String(e)))
                      }
                    >
                      <Square />
                      Cancel
                    </button>
                  ) : (
                    <button
                      onClick={() => {
                        setGoal(run.goal);
                        setLive(run.mode === "live");
                        select("");
                      }}
                    >
                      <RefreshCw />
                      Reuse goal
                    </button>
                  )}
                </div>
                <h2>{run.goal}</h2>
                <strong>{run.error}</strong>
                {run.result && (
                  <article className="card">
                    <div className="row">
                      <small>Final answer</small>
                      <button onClick={() => download(run)}>
                        <Download />
                        Download
                      </button>
                    </div>
                    <pre>{run.result}</pre>
                    <p>Reviewer feedback · {run.review?.feedback}</p>
                  </article>
                )}
                <h3>Workflow</h3>
                {run.nodes.map((n, i) => (
                  <details key={i}>
                    <summary>
                      <em className={n.status}>
                        {n.status === "done" ? <Check /> : <Clock3 />}
                      </em>
                      <div>
                        {i + 1}. {n.title}
                        <p>
                          {n.role}{" "}
                          {n.after.length
                            ? " · Depends on " +
                              n.after.map((j) => j + 1).join(", ")
                            : ""}
                        </p>
                      </div>
                      <small>{labels[n.status]}</small>
                    </summary>
                    {n.tools?.map((t, j) => (
                      <p key={j}>MCP · {t.name} · {t.success ? "Success" : "Failed"}</p>
                    ))}
                    <pre>{n.output || "No output yet."}</pre>
                  </details>
                ))}
              </>
            )
          )}
        </section>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
