import React, { useCallback, useEffect, useState } from "react";
import { ArrowLeft, Ban, EyeOff, Loader2, RefreshCw, ThumbsDown, ThumbsUp, Trash2 } from "lucide-react";
import { api } from "../../hooks/useApi";
import type {
  AppSettings,
  CodingMemoryConfig,
  CodingMemoryContrast,
  CodingMemoryItem,
  CodingMemoryProject,
  CodingMemoryProjectDetail,
  CodingMemoryRun,
} from "../../types";

// Mirrors backend/config.py CodingMemoryConfig, used when an older config has no section yet.
export const CODING_MEMORY_DEFAULTS: CodingMemoryConfig = {
  enabled: false,
  inject_brief: true,
  max_brief_tokens: 250,
  max_items_per_project: 200,
  serve_recipes: true,
  similarity_floor: 0.45,
  max_recall_tokens: 600,
  enrich_with_llm: true,
};

function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative w-11 h-6 shrink-0 rounded-full transition-all duration-200 border-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400 ${
        checked ? "bg-blue-500" : "bg-neutral-600/50"
      }`}
    >
      <span
        className={`absolute top-0.5 left-0.5 w-[18px] h-[18px] rounded-full transition-all duration-200 shadow ${
          checked ? "translate-x-[20px] bg-white" : "translate-x-0 bg-neutral-400"
        }`}
      />
    </button>
  );
}

const day = (ts: number | null | undefined) => (ts ? new Date(ts * 1000).toLocaleDateString() : "—");

const STATUS_TEXT: Record<CodingMemoryRun["status"], string> = {
  pending: "Waiting for a signal",
  admitted: "Worked",
  failure: "Did not work",
};

function ItemRow({ item, onHide }: { item: CodingMemoryItem; onHide: () => void }) {
  const detail = item.kind === "command"
    ? `worked ${item.successes}×, last ${day(item.last_ok)}${item.failures_since_ok ? `, ${item.failures_since_ok} failed since` : ""}`
    : item.kind === "fix"
      ? `last ${day(item.last_ok)}`
      : item.uses ? `used ${item.uses}×, ${item.use_failures} ended badly` : "not used yet";
  return (
    <li className="flex items-start gap-2 py-1.5">
      <span className="mt-0.5 w-16 shrink-0 text-2xs uppercase tracking-wide text-th-text-muted">
        {item.kind === "command" ? item.category : item.kind}
      </span>
      <div className="min-w-0 flex-1">
        <p className={`whitespace-pre-wrap break-words text-xs ${item.shown ? "text-th-text-primary" : "text-th-text-muted line-through"}`}>
          {item.kind === "command" && item.cwd !== "." ? `cd ${item.cwd} && ` : ""}{item.text}
        </p>
        <p className="text-2xs text-th-text-muted">
          {detail}{!item.shown && " · not used now (no longer fits the files, or kept failing)"}
        </p>
      </div>
      <button type="button" onClick={onHide} title="Remove" aria-label="Remove" className="shrink-0 p-1 text-th-text-muted hover:text-th-text-primary">
        <EyeOff size={13} />
      </button>
    </li>
  );
}

const GROUP_TEXT: Record<CodingMemoryContrast["kind"], string> = {
  retry: "a retry in one session",
  task: "the same task",
  intent: "similar changes",
};

function ContrastRow({ c, onHide }: { c: CodingMemoryContrast; onHide: () => void }) {
  return (
    <li className="flex items-start gap-2 py-1.5">
      <span className="mt-0.5 w-16 shrink-0 text-2xs uppercase tracking-wide text-th-text-muted">compare</span>
      <div className={`min-w-0 flex-1 text-xs ${c.shown ? "text-th-text-primary" : "text-th-text-muted"}`}>
        <p className="break-words">{c.when_text || "A similar task"}</p>
        <ul className="mt-0.5 space-y-0.5">
          {c.do.map((d) => <li key={`d${d}`} className="break-words">✓ {d}</li>)}
          {c.avoid.map((d) => <li key={`a${d}`} className="break-words">✗ {d}</li>)}
          {c.why && <li className="break-words text-th-text-secondary">{c.why}</li>}
        </ul>
        <p className="text-2xs text-th-text-muted">
          {c.n_pass} worked, {c.n_fail} did not · from {GROUP_TEXT[c.kind]}
          {c.uses ? ` · used ${c.uses}×, ${c.use_failures} ended badly` : ""}
          {!c.shown && " · not used now (too little evidence, or kept failing)"}
        </p>
      </div>
      <button type="button" onClick={onHide} title="Remove" aria-label="Remove" className="shrink-0 p-1 text-th-text-muted hover:text-th-text-primary">
        <EyeOff size={13} />
      </button>
    </li>
  );
}

function RunRow({ run, onLabel, onExclude }: {
  run: CodingMemoryRun;
  onLabel: (worked: boolean) => void;
  onExclude: () => void;
}) {
  const userLabel = run.labels.user;
  return (
    <li className="py-2 space-y-1">
      <div className="flex items-start gap-2">
        <p className="min-w-0 flex-1 text-xs text-th-text-primary line-clamp-2" title={run.task_text}>
          {run.intent || run.task_text || "(no task text)"}
        </p>
        <span className={`shrink-0 text-2xs ${run.status === "admitted" ? "text-emerald-500" : run.status === "failure" ? "text-red-400" : "text-th-text-muted"}`}>
          {run.excluded ? "Not learned from" : STATUS_TEXT[run.status]}
        </span>
      </div>
      <p className="text-2xs text-th-text-muted">
        {day(run.created_at)} · {run.data.files.length} file{run.data.files.length === 1 ? "" : "s"}
        {Object.entries(run.labels).map(([k, v]) => ` · ${k}: ${v}`).join("")}
      </p>
      {!run.excluded && (
        <div className="flex items-center gap-1">
          <button type="button" onClick={() => onLabel(true)} aria-pressed={userLabel === "success"} title="It worked"
            className={`rounded p-1 ${userLabel === "success" ? "text-emerald-500" : "text-th-text-muted hover:text-th-text-primary"}`}>
            <ThumbsUp size={13} />
          </button>
          <button type="button" onClick={() => onLabel(false)} aria-pressed={userLabel === "failure"} title="It did not work"
            className={`rounded p-1 ${userLabel === "failure" ? "text-red-400" : "text-th-text-muted hover:text-th-text-primary"}`}>
            <ThumbsDown size={13} />
          </button>
          <button type="button" onClick={onExclude} title="Don't learn from this run"
            className="ml-auto flex items-center gap-1 rounded px-1.5 py-0.5 text-2xs text-th-text-muted hover:text-th-text-primary">
            <Ban size={12} /> Don't learn
          </button>
        </div>
      )}
    </li>
  );
}

/** What Otto learned in one project: the brief the agent sees, commands, recipes and lessons, and the runs. */
export function ProjectMemoryView({ projectId, onForgotten }: { projectId: string; onForgotten?: () => void }) {
  const [data, setData] = useState<CodingMemoryProjectDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmForget, setConfirmForget] = useState(false);

  const load = useCallback(() => {
    setError(null);
    api.getCodingMemoryProject(projectId).then(setData).catch((e) => setError(e?.message || "Could not load"));
  }, [projectId]);
  useEffect(() => { load(); }, [load]);

  const act = (p: Promise<unknown>) => p.then(load).catch((e) => setError(e?.message || "Failed"));

  if (error) return <p className="text-xs text-red-400">{error}</p>;
  if (!data) return <Loader2 size={14} className="animate-spin text-th-text-muted" />;
  const facts = data.items;
  const learned = data.learned;
  return (
    <div className="space-y-4">
      <section className="space-y-1.5">
        <h4 className="text-xs font-medium text-th-text-primary">What the coding agent is told</h4>
        {data.brief
          ? <pre className="whitespace-pre-wrap rounded-lg bg-th-inset-bg p-2 font-mono text-2xs text-th-text-secondary">{data.brief}</pre>
          : <p className="text-2xs text-th-text-muted">Nothing yet. Commands appear after they work in a run here.</p>}
      </section>
      {facts.length > 0 && (
        <section>
          <h4 className="text-xs font-medium text-th-text-primary">Commands and fixes</h4>
          <ul className="divide-y divide-th-border">
            {facts.map((it) => <ItemRow key={it.id} item={it} onHide={() => act(api.hideCodingMemoryItem(it.id))} />)}
          </ul>
        </section>
      )}
      {learned.length > 0 && (
        <section>
          <h4 className="text-xs font-medium text-th-text-primary">Recipes and lessons</h4>
          <ul className="divide-y divide-th-border">
            {learned.map((it) => <ItemRow key={it.id} item={it} onHide={() => act(api.hideCodingMemoryItem(it.id))} />)}
          </ul>
        </section>
      )}
      {(data.contrasts?.length ?? 0) > 0 && (
        <section>
          <h4 className="text-xs font-medium text-th-text-primary">What worked vs what did not</h4>
          <p className="text-2xs text-th-text-muted">
            From attempts at the same task where some worked and some did not. Shown to the agent first when it asks
            for a similar change.
          </p>
          <ul className="divide-y divide-th-border">
            {data.contrasts!.map((c) => <ContrastRow key={c.id} c={c} onHide={() => act(api.hideCodingMemoryContrast(c.id))} />)}
          </ul>
        </section>
      )}
      {data.runs.length > 0 && (
        <section>
          <h4 className="text-xs font-medium text-th-text-primary">Runs</h4>
          <p className="text-2xs text-th-text-muted">
            A run teaches a recipe once you mark it as worked, or once its checks passed and you moved on without undoing it.
            Reverting a turn marks it as not working.
          </p>
          <ul className="divide-y divide-th-border">
            {data.runs.map((r) => (
              <RunRow
                key={r.id}
                run={r}
                onLabel={(worked) => act(api.sendCodingMemoryFeedback(r.session_id, worked, r.user_index))}
                onExclude={() => act(api.excludeCodingMemoryRun(r.id))}
              />
            ))}
          </ul>
        </section>
      )}
      <div className="flex items-center gap-2 border-t border-th-border pt-3">
        <button type="button" onClick={load} className="flex items-center gap-1 text-2xs text-th-text-muted hover:text-th-text-primary">
          <RefreshCw size={12} /> Refresh
        </button>
        {confirmForget ? (
          <span className="ml-auto flex items-center gap-2 text-2xs">
            <span className="text-th-text-secondary">Forget everything learned in this project?</span>
            <button type="button" className="text-red-400 hover:underline"
              onClick={() => api.forgetCodingMemoryProject(projectId).then(() => onForgotten?.()).catch((e) => setError(e?.message || "Failed"))}>
              Forget
            </button>
            <button type="button" className="text-th-text-muted hover:underline" onClick={() => setConfirmForget(false)}>Cancel</button>
          </span>
        ) : (
          <button type="button" onClick={() => setConfirmForget(true)} className="ml-auto flex items-center gap-1 text-2xs text-th-text-muted hover:text-red-400">
            <Trash2 size={12} /> Forget project
          </button>
        )}
      </div>
    </div>
  );
}

/** Code tab inspector: this project's memory and a quick "did the last change work?". */
export function CodeProjectMemory({ hostPath, sessionId }: { hostPath: string; sessionId: string | null }) {
  const [projectId, setProjectId] = useState<string | null>(null);
  const [known, setKnown] = useState(false);
  const [answered, setAnswered] = useState<"success" | "failure" | null>(null);
  const [rev, setRev] = useState(0);

  useEffect(() => {
    let live = true;
    api.codingMemoryProjectByPath(hostPath)
      .then((r) => { if (live) { setProjectId(r.project_id); setKnown(r.known); } })
      .catch(() => { if (live) setProjectId(null); });
    return () => { live = false; };
  }, [hostPath, rev]);
  useEffect(() => { setAnswered(null); }, [sessionId]);

  const answer = (worked: boolean) => {
    if (!sessionId) return;
    api.sendCodingMemoryFeedback(sessionId, worked)
      .then(() => { setAnswered(worked ? "success" : "failure"); setRev((n) => n + 1); })
      .catch(() => undefined);
  };

  return (
    <div className="space-y-3">
      {sessionId && (
        <div className="flex items-center gap-2 rounded-lg border border-th-border px-2.5 py-2 text-xs">
          <span className="text-th-text-secondary">Did the last change work?</span>
          <button type="button" onClick={() => answer(true)} aria-pressed={answered === "success"} title="It worked"
            className={`ml-auto rounded p-1 ${answered === "success" ? "text-emerald-500" : "text-th-text-muted hover:text-th-text-primary"}`}>
            <ThumbsUp size={14} />
          </button>
          <button type="button" onClick={() => answer(false)} aria-pressed={answered === "failure"} title="It did not work"
            className={`rounded p-1 ${answered === "failure" ? "text-red-400" : "text-th-text-muted hover:text-th-text-primary"}`}>
            <ThumbsDown size={14} />
          </button>
        </div>
      )}
      {projectId && known
        ? <ProjectMemoryView key={`${projectId}:${rev}`} projectId={projectId} onForgotten={() => setRev((n) => n + 1)} />
        : <p className="text-2xs text-th-text-muted">Nothing learned in this project yet. Turn on Coding memory under Memory → Coding.</p>}
    </div>
  );
}

/** Memory → Coding: the switches, and what was learned per project. */
export function CodingMemoryPanel({
  settings,
  setSettings,
}: {
  settings: AppSettings;
  setSettings: React.Dispatch<React.SetStateAction<AppSettings | null>>;
}) {
  const cfg = { ...CODING_MEMORY_DEFAULTS, ...(settings.coding_memory ?? {}) };
  const [projects, setProjects] = useState<CodingMemoryProject[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const patch = (p: Partial<CodingMemoryConfig>) =>
    setSettings((prev) => prev ? { ...prev, coding_memory: { ...CODING_MEMORY_DEFAULTS, ...(prev.coding_memory ?? {}), ...p } } : prev);

  const load = useCallback(() => {
    api.listCodingMemoryProjects().then((r) => setProjects(r.projects)).catch((e) => { setError(e?.message || "Could not load"); setProjects([]); });
  }, []);
  useEffect(() => { load(); }, [load, cfg.enabled]);

  if (selected) {
    const proj = projects?.find((p) => p.id === selected);
    return (
      <div className="space-y-3">
        <button type="button" onClick={() => { setSelected(null); load(); }} className="flex items-center gap-1 text-xs text-th-text-muted hover:text-th-text-primary">
          <ArrowLeft size={13} /> All projects
        </button>
        <div>
          <p className="text-sm font-medium text-th-text-primary">{proj?.name ?? selected}</p>
          <p className="text-2xs text-th-text-muted">{proj?.remote || proj?.root}</p>
        </div>
        <ProjectMemoryView projectId={selected} onForgotten={() => { setSelected(null); load(); }} />
      </div>
    );
  }

  const toggles: { key: keyof CodingMemoryConfig; label: string; help: string }[] = [
    { key: "inject_brief", label: "Tell the agent known commands", help: "Adds a few lines (build, test, lint commands that worked, and fixes) when a coding session starts in the project." },
    { key: "serve_recipes", label: "Recipes from earlier changes", help: "Gives the coding agent recall_project_procedure: which files changed together and which checks passed in similar changes." },
    { key: "enrich_with_llm", label: "Write lessons with the memory model", help: "One model call per run you mark (or that passed its checks and was kept), for a short intent and up to 3 lessons." },
  ];

  return (
    <div className="space-y-4">
      <div className="bg-th-card-bg border border-th-card-border rounded-xl p-5 space-y-3">
        <div className="flex items-start gap-3">
          <Switch checked={cfg.enabled} onChange={(v) => patch({ enabled: v })} label="Coding memory" />
          <div className="min-w-0">
            <p className="text-sm font-medium text-th-text-primary">Coding memory</p>
            <p className="text-[12px] text-th-text-tertiary mt-0.5 leading-relaxed">
              {cfg.enabled
                ? "The coding agent remembers, per project, which commands work and how earlier changes were made and checked."
                : "Off. The coding agent starts every session in a project from scratch."}
            </p>
          </div>
        </div>
        <ul className="text-2xs text-th-text-muted space-y-1 pl-14 list-disc">
          <li>Nothing is shared between projects. Commands are only kept after they ran successfully.</li>
          <li>No file contents or diffs are stored; anything that looks like a credential is skipped.</li>
          <li>Changes apply to new sessions.</li>
        </ul>
        {cfg.enabled && (
          <div className="border-t border-th-border pt-3 space-y-3">
            {toggles.map((t) => (
              <div key={t.key} className="flex items-start gap-3">
                <Switch checked={Boolean(cfg[t.key])} onChange={(v) => patch({ [t.key]: v } as Partial<CodingMemoryConfig>)} label={t.label} />
                <div className="min-w-0">
                  <p className="text-xs font-medium text-th-text-primary">{t.label}</p>
                  <p className="text-2xs text-th-text-tertiary leading-relaxed">{t.help}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="bg-th-card-bg border border-th-card-border rounded-xl p-5 space-y-2">
        <div className="flex items-center">
          <p className="text-sm font-medium text-th-text-primary">Projects</p>
          <button type="button" onClick={load} title="Refresh" aria-label="Refresh" className="ml-auto p-1 text-th-text-muted hover:text-th-text-primary">
            <RefreshCw size={13} />
          </button>
        </div>
        {error && <p className="text-xs text-red-400">{error}</p>}
        {projects === null ? (
          <Loader2 size={14} className="animate-spin text-th-text-muted" />
        ) : projects.length === 0 ? (
          <p className="text-2xs text-th-text-muted">Nothing learned yet.</p>
        ) : (
          <ul className="divide-y divide-th-border">
            {projects.map((p) => (
              <li key={p.id}>
                <button type="button" onClick={() => setSelected(p.id)} className="w-full py-2 text-left hover:bg-th-hover-bg rounded px-1">
                  <p className="text-xs text-th-text-primary">{p.name}</p>
                  <p className="text-2xs text-th-text-muted">{p.remote || p.root} · {p.items} item{p.items === 1 ? "" : "s"} · {p.runs} run{p.runs === 1 ? "" : "s"}</p>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
