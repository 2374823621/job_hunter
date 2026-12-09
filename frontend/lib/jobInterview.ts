import { userStorageKey } from "@/lib/api";
import type { Job } from "@/lib/jobhunterApi";

export type JobInterview = {
  company: string; title: string; jobDescription: string; city: string; salary: string;
};

const KEY = "job_hunter_prefill_from_job";
export const INTERVIEW_JD_LIMIT = 4000;

export function saveJobInterview(job: Job) {
  const draft: JobInterview = {
    company: job.company ?? "", title: job.title, city: job.city ?? "", salary: job.salary ?? "",
    jobDescription: job.full_jd?.trim() || job.description?.trim() || job.requirements?.trim() || "",
  };
  sessionStorage.setItem(userStorageKey(KEY), JSON.stringify(draft));
}

export function readJobInterview(): JobInterview | null {
  try {
    const stored = sessionStorage.getItem(userStorageKey(KEY));
    if (!stored) return null;
    const value = JSON.parse(stored);
    const fields = ["title", "company", "jobDescription", "city", "salary"];
    if (value && fields.every(key => typeof value[key] === "string")) return value;
  } catch { /* A new interview can be opened without storage. */ }
  return null;
}

export function clearJobInterview() {
  try { sessionStorage.removeItem(userStorageKey(KEY)); } catch { /* Optional storage. */ }
}

export function catalogMatch<T extends { name: string }>(source: string, options: T[]) {
  const normalize = (value: string) => value.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const name = normalize(source);
  if (!name) return undefined;
  return options.find(item => normalize(item.name) === name) ?? options
    .filter(item => { const key = normalize(item.name); return key.length >= 2 && name.includes(key); })
    .sort((a, b) => normalize(b.name).length - normalize(a.name).length)[0];
}
