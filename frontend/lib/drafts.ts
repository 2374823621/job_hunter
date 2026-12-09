import { userStorageKey } from "@/lib/api";

const TTL_MS = 7 * 24 * 60 * 60 * 1000;

/** Session-scoped storage survives refresh without leaving drafts on disk indefinitely. */
export function loadDraft<T>(name: string): T | null {
  try {
    const key = userStorageKey(`fa_draft:${name}`);
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    const record = JSON.parse(raw);
    if (typeof record.at !== "number" || Date.now() - record.at > TTL_MS) {
      sessionStorage.removeItem(key);
      return null;
    }
    return record.value as T;
  } catch { return null; }
}

export function saveDraft(name: string, value: unknown): void {
  try {
    sessionStorage.setItem(userStorageKey(`fa_draft:${name}`), JSON.stringify({ at: Date.now(), value }));
  } catch { /* In-memory editing still works when browser storage is unavailable. */ }
}

export function removeDraft(name: string): void {
  try { sessionStorage.removeItem(userStorageKey(`fa_draft:${name}`)); } catch {}
}

/** Remove all browser drafts belonging to a deleted interview session. */
export function clearSessionDrafts(sessionId: number | string): void {
  if (typeof window === "undefined") return;
  const sid = String(sessionId).trim();
  if (!sid) return;
  try {
    const exactAnswer = userStorageKey(`fa_draft:answer:${sid}`);
    const codePrefix = userStorageKey(`fa_draft:code:${sid}:`);
    const codeSubPrefix = userStorageKey(`fa_draft:code-sub:${sid}:`);
    const toRemove: string[] = [];
    for (let i = 0; i < sessionStorage.length; i += 1) {
      const k = sessionStorage.key(i);
      if (!k) continue;
      if (
        k === exactAnswer ||
        k.startsWith(codePrefix) ||
        k.startsWith(codeSubPrefix)
      ) {
        toRemove.push(k);
      }
    }
    for (const k of toRemove) {
      sessionStorage.removeItem(k);
    }
  } catch {
    /* Ignore storage access errors. */
  }
}
