import { useCallback, useEffect, useState, type FormEvent } from "react";

import { Badge, btnCls } from "@/components/ui";
import { jobhunter, write, type Job, type Schedule, type ScheduleDetail } from "@/lib/jobhunterApi";
import { control, Field, note } from "./JobControls";
import { Dialog, ReceiptTable } from "./JobDialogs";

const statusLabel: Record<string, string> = {
  pending: "待执行", running: "投递中", completed: "已完成", error: "执行异常", needs_selection: "待选择岗位",
};

function ScheduleHistory({ id, refresh }: { id: string; refresh: string }) {
  const [detail, setDetail] = useState<ScheduleDetail>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    jobhunter<ScheduleDetail>(`/schedule/${id}/details`, { signal: controller.signal })
      .then(data => { setDetail(data); setError(""); })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [id, refresh]);
  if (error || !detail) return <p className={note}>{error || "正在加载岗位与投递记录…"}</p>;
  return <div className="space-y-3 py-2">
    <p className={note}>待投递 {detail.pending_count} 个。已成功及结果未知的岗位会跳过。</p>
    <ReceiptTable rows={detail.jobs} />
    <h4 className="font-medium">执行记录</h4>
    {detail.runs.length ? detail.runs.map(run => <details key={run.id} className="rounded-lg border border-sky-100 p-2 dark:border-slate-700">
      <summary className="cursor-pointer text-sm">{run.started_at?.replace("T", " ")} · {statusLabel[run.status] || run.status}</summary>
      {run.error && <p className={note}>{run.error}</p>}
      <ReceiptTable rows={run.results} />
    </details>) : <p className={note}>尚未执行。</p>}
  </div>;
}

export default function ScheduleDialog({ jobs, onClose, onRefresh }: {
  jobs: Job[]; onClose: () => void; onRefresh: () => void;
}) {
  const [tasks, setTasks] = useState<Schedule[]>([]);
  const [name, setName] = useState("");
  const [time, setTime] = useState("09:00");
  const [kind, setKind] = useState<Schedule["schedule_type"]>("daily");
  const [edit, setEdit] = useState<string>();
  const [selected, setSelected] = useState(jobs);
  const [opened, setOpened] = useState(new Set<string>());
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const refresh = useCallback(async (signal?: AbortSignal) => {
    try { setTasks((await jobhunter<{ tasks: Schedule[] }>("/schedule", { signal })).tasks); }
    catch (error) { if (!signal?.aborted) setStatus(error instanceof Error ? error.message : "读取定时任务失败"); }
  }, []);
  const running = tasks.some(task => task.last_status === "running");
  const onFinish = onRefresh;
  useEffect(() => {
    const abort = new AbortController();
    void refresh(abort.signal);
    return () => abort.abort();
  }, [refresh]);
  useEffect(() => {
    if (!running) return;
    const timer = setTimeout(() => { void refresh(); }, 2200);
    return () => clearTimeout(timer);
  }, [refresh, running, tasks]);
  useEffect(() => { if (!running && tasks.some(task => task.last_run)) onFinish(); }, [running, tasks, onFinish]);

  function reset() {
    setName(""); setTime("09:00"); setKind("daily"); setEdit(undefined); setSelected(jobs);
  }
  async function action(run: () => Promise<void>) {
    setBusy(true); setStatus("");
    try { await run(); await refresh(); }
    catch (error) { setStatus(error instanceof Error ? error.message : "操作失败"); }
    finally { setBusy(false); }
  }
  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!name.trim() || !selected.length) return;
    void action(async () => {
      await jobhunter(edit ? "/schedule/" + edit : "/schedule", write(edit ? "PUT" : "POST", {
        name: name.trim(), schedule_type: kind, schedule_time: time, job_ids: selected.map(job => job.id),
      }));
      setStatus(edit ? "定时任务已更新。" : "定时任务已创建。");
      reset();
    });
  }
  function editTask(id: string) {
    void action(async () => {
      const detail = await jobhunter<ScheduleDetail>(`/schedule/${id}/details`);
      setEdit(id); setName(detail.task.name); setTime(detail.task.schedule_time); setKind(detail.task.schedule_type);
      setSelected(detail.jobs.filter(job => job.delivery_status !== "已删除"));
    });
  }

  return <Dialog title="定时投递" onClose={onClose}>
    <div className="space-y-5">
      <form onSubmit={save} className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-semibold">{edit ? "编辑任务" : "新建任务"}</h3>
          {edit && <button type="button" className={btnCls("ghost", "sm")} onClick={reset}>新建任务</button>}
        </div>
        <div className="grid gap-3 sm:grid-cols-3">
          <Field label="任务名称"><input className={control} value={name} maxLength={100} required onChange={event => setName(event.target.value)} /></Field>
          <Field label="执行方式"><select className={control} value={kind} onChange={event => setKind(event.target.value as Schedule["schedule_type"])}>
            <option value="daily">每天</option><option value="once">仅一次</option>
          </select></Field>
          <Field label="执行时间（Windows 本机）"><input type="time" className={control} value={time} required onChange={event => setTime(event.target.value)} /></Field>
        </div>
        <details><summary className="cursor-pointer text-sm">已选 {selected.length} 个岗位</summary>
          <ul className="mt-2 max-h-32 list-disc overflow-y-auto pl-5 text-sm">
            {selected.map(job => <li key={job.id}>{job.title} · {job.company || "—"}</li>)}
          </ul>
        </details>
        <div className="flex flex-wrap gap-2">
          <button className={btnCls()} disabled={busy || !selected.length}>{edit ? "保存修改" : "创建任务"}</button>
          <button type="button" className={btnCls("secondary")} onClick={() => setSelected(jobs)}>使用岗位库当前选中项</button>
        </div>
      </form>
      {status && <p role="status" className={note}>{status}</p>}
      <div className="border-t border-sky-100 pt-4 dark:border-slate-700">
        <h3 className="font-semibold">已有任务</h3>
        {!tasks.length && <p className={note + " mt-2"}>暂无定时投递。</p>}
        {tasks.map(task => {
          const inProgress = task.last_status === "running";
          return <section key={task.id} className="space-y-2 border-b border-sky-100 py-4 last:border-b-0 dark:border-slate-700">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="font-semibold">{task.name}</h4>
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={task.enabled} disabled={busy || inProgress || !task.job_ids?.length}
                  onChange={event => {
                    const enabled = event.target.checked;
                    void action(async () => { await jobhunter(`/schedule/${task.id}/toggle`, write("POST", { enabled })); });
                  }} />启用 {task.name}
              </label>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={inProgress ? "sky" : "zinc"}>{statusLabel[task.last_status || ""] || "待执行"}</Badge>
              <span className={note}>{task.job_ids?.length ?? 0} 个岗位 · {task.schedule_type === "daily" ? "每天" : "仅一次"} {task.schedule_time}</span>
            </div>
            {task.last_message && <p className={note}>{task.last_message}</p>}
            <div className="flex flex-wrap gap-2">
              <button type="button" className={btnCls("primary", "sm")} disabled={busy || inProgress || !task.job_ids?.length}
                onClick={() => {
                  if (!confirm(`立即执行「${task.name}」并发送招呼语？`)) return;
                  void action(async () => {
                    await jobhunter(`/schedule/${task.id}/run`, { method: "POST" });
                    setOpened(prev => new Set(prev).add(task.id));
                    setStatus("已触发投递，可展开下方查看结果。");
                    setTimeout(() => void refresh(), 650);
                  });
                }}>立即执行</button>
              <button type="button" className={btnCls("secondary", "sm")} disabled={busy || inProgress} onClick={() => editTask(task.id)}>编辑</button>
              <button type="button" className={btnCls("ghost", "sm", "text-red-700 dark:text-red-300")} disabled={busy || inProgress}
                onClick={() => {
                  if (!confirm(`删除定时投递「${task.name}」？`)) return;
                  void action(async () => {
                    await jobhunter(`/schedule/${task.id}`, { method: "DELETE" });
                    if (edit === task.id) reset();
                    setStatus("定时任务已删除。");
                  });
                }}>删除</button>
            </div>
            <details open={opened.has(task.id)} onToggle={event => {
              const open = event.currentTarget.open;
              setOpened(prev => {
                if (prev.has(task.id) === open) return prev;
                const next = new Set(prev);
                if (open) next.add(task.id);
                else next.delete(task.id);
                return next;
              });
            }}>
              <summary className="cursor-pointer text-sm text-sky-800 dark:text-sky-200">查看岗位与投递记录</summary>
              {opened.has(task.id) && <ScheduleHistory id={task.id}
                refresh={[task.last_run, task.last_status, task.last_message, task.job_ids?.join(",")].join("|")} />}
            </details>
          </section>;
        })}
      </div>
    </div>
  </Dialog>;
}


