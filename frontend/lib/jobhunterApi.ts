import { ApiError, errorDetail, getToken } from "@/lib/api";

const BASE = "/api/jobhunter";

export type Job = {
  id: number;
  title: string;
  company?: string;
  city?: string;
  salary?: string;
  platform?: string;
  link?: string;
  employment_type?: string;
  monthly_salary_max?: number | null;
  score?: number | null;
  score_stale?: boolean;
  resume_version?: string;
  recommendation_reason?: string;
  recommendation?: string;
  match_reason?: string;
  full_jd?: string;
  data_completeness?: string;
  description?: string;
  requirements?: string;
  greeting?: string;
  delivery_status?: string;
  delivery_error?: string;
  detail_status?: string;
  detail_source?: string;
  detail_error?: string;
  detail_fetched_at?: string;
  score_basis?: string;
  hr_name?: string;
  hr_title?: string;
  hr_active?: string;
  hr_online?: boolean;
  company_scale?: string;
  industry?: string;
  address?: string;
  exclusion_reasons?: string[];
};

export type Resume = { id: string; name: string; version?: string };
export type JobFilters = {
  keyword: string; company: string; city: string; platform: string;
  employment_type: string; score_status: string; delivery_status: string; hr_active: string;
  exclude_companies: string; exclude_titles: string; exclude_recruiters: string;
  min_monthly_salary: string; unknown_policy: string;
};
export const emptyFilters: JobFilters = {
  keyword: "", company: "", city: "", platform: "", employment_type: "", score_status: "",
  delivery_status: "", hr_active: "", exclude_companies: "", exclude_titles: "", exclude_recruiters: "",
  min_monthly_salary: "", unknown_policy: "keep",
};

export type Library = { jobs: Job[]; total: number; excluded: Job[]; excluded_total: number };
export type LibraryStats = {
  total: number; platforms: Record<string, number>; cities: Record<string, number>;
  employment_types: Record<string, number>; details_ready: number; scored_current: number;
  score_stale: number; avg_score: number | null; salary_known: number;
};
export type ScoreStats = {
  total: number; avg_score: number; max_score: number; min_score: number; counts: Record<string, number>;
};

export type Receipt = Pick<Job, "title" | "company" | "city" | "salary" | "link" | "delivery_status" | "delivery_error"> & {
  status?: string; error?: string;
};
export type Schedule = {
  id: string; name: string; schedule_type: "daily" | "once"; schedule_time: string;
  job_ids: number[]; enabled: boolean; last_status?: string; last_run?: string; last_message?: string;
};
export type ScheduleDetail = {
  task: Schedule; jobs: Job[]; pending_count: number;
  runs: { id: number; started_at: string; status: string; error?: string; results: Receipt[] }[];
};

export type TaskKind = "collection" | "matching" | "details" | "delivery";
export type ActiveTask = { id: string; kind: TaskKind };
export type TaskState = {
  status: "queued" | "running" | "completed" | "error" | "cancelled" | "not_found";
  progress: number; log: string; error: string | null;
  result?: {
    kind?: string; city?: string; platform?: string; employment_type?: string; stats?: ScoreStats;
    results?: (Receipt & { id?: number })[];
  } | null;
};

export async function jobhunter<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  const token = getToken();
  if (!token) throw new ApiError(401, "请先登录账号");
  headers.set("Authorization", "Bearer " + token);
  const response = await fetch(BASE + path, { ...options, headers, cache: "no-store" });
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new ApiError(response.status, errorDetail(data?.error ?? data?.detail, `岗位工作台请求失败（${response.status}）`));
  }
  return data as T;
}

export function write(method: string, data: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) };
}

export function listJobs(filters: JobFilters, signal?: AbortSignal) {
  const { exclude_companies, exclude_titles, exclude_recruiters, min_monthly_salary, unknown_policy, ...search } = filters;
  const words = (value: string) => value.split(/[,，\n]/).map(item => item.trim()).filter(Boolean);
  const params = new URLSearchParams(Object.entries(search).map(([key, value]) => [key, value.trim()]));
  params.set("rules", JSON.stringify({
    exclude_companies: words(exclude_companies), exclude_titles: words(exclude_titles),
    exclude_recruiters: words(exclude_recruiters),
    min_monthly_salary: min_monthly_salary === "" ? null : Number(min_monthly_salary), unknown_policy,
  }));
  return jobhunter<Library>("/jobs?" + params, { signal });
}

export function isActive(state: TaskState) {
  return state.status === "queued" || state.status === "running";
}

export function watchTask(id: string, onUpdate: (state: TaskState) => void, onStatus: (message: string) => void) {
  const controller = new AbortController();
  const key = encodeURIComponent(id);
  let source: EventSource | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let polling = false;
  function stop() {
    controller.abort();
    source?.close();
    clearTimeout(timer);
  }
  function update(state: TaskState) {
    if (controller.signal.aborted) return;
    onUpdate(state);
    if (!isActive(state)) stop();
  }
  async function poll() {
    try {
      update(await jobhunter<TaskState>("/status/" + key, { signal: controller.signal }));
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && [401, 403].includes(error.status)) {
        onStatus("登录或宿主机网关连接已失效，恢复后可重新打开岗位工作台继续查看。");
        stop();
        return;
      }
      onStatus("暂时读不到进度，正在重连。已提交的任务继续在宿主机运行。");
    }
    if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
  }
  function fallback() {
    if (controller.signal.aborted || polling) return;
    polling = true;
    source?.close();
    onStatus("实时连接已中断，正在通过任务状态接口恢复。");
    void poll();
  }
  const token = getToken();
  if (!token || !/^[\w.-]+$/.test(token) || typeof EventSource === "undefined") {
    fallback();
  } else {
    // Native EventSource can't set Authorization. The cookie only travels with progress requests.
    const secure = location.protocol === "https:" ? "; Secure" : "";
    document.cookie = `job_hunter_jh_events=${token}; Path=${BASE}/events/; SameSite=Strict; Max-Age=120${secure}`;
    source = new EventSource(BASE + "/events/" + key);
    source.onerror = fallback;
    source.onmessage = (event) => {
      onStatus("");
      try { update(JSON.parse(event.data)); } catch { fallback(); }
    };
  }
  return stop;
}

export function safeJobLink(value?: string) {
  try {
    const url = new URL(value || "");
    if (url.protocol !== "https:" || url.username || url.password || url.port) return "";
    const host = url.hostname.replace(/\.$/, "");
    const valid = (["zhipin.com", "www.zhipin.com"].includes(host) && /^\/job_detail\/[\w~-]+\.html$/.test(url.pathname))
      || (["liepin.com", "www.liepin.com"].includes(host) && /^\/(job|a)\/\d+\.shtml$/.test(url.pathname));
    return valid ? url.href : "";
  } catch { return ""; }
}

export const sourceNames: Record<string, string> = { boss: "BOSS 直聘", liepin: "猎聘" };
export const employmentNames: Record<string, string> = { full_time: "全职", internship: "实习", unknown: "未分类" };
