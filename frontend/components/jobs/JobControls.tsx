import { useRef, useState, type ReactNode } from "react";

import { Card, btnCls } from "@/components/ui";
import { employmentNames, sourceNames, type JobFilters, type Resume } from "@/lib/jobhunterApi";
import { CITY_DATA } from "./cities";

export const control = "h-10 w-full rounded-xl border border-zinc-300 bg-white px-3 text-sm text-zinc-800 outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100";
export const textarea = control.replace("h-10", "py-2.5");
export const note = "text-sm leading-6 text-zinc-600 dark:text-zinc-300";
const heading = "text-base font-semibold text-zinc-900 dark:text-zinc-50";

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="block min-w-0 space-y-1.5"><span className="block text-sm font-medium">{label}</span>{children}</label>;
}

export function Options({ values, all = "全部" }: { values: Record<string, string>; all?: string }) {
  return <><option value="">{all}</option>{Object.entries(values).map(([key, label]) => <option value={key} key={key}>{label}</option>)}</>;
}

export function CollectCard({ busy, onCollect }: { busy: boolean; onCollect: (body: FormData) => void }) {
  const [platform, setPlatform] = useState("boss");
  const [province, setProvince] = useState<keyof typeof CITY_DATA>("直辖市");
  const [city, setCity] = useState("上海");
  const [employment, setEmployment] = useState("");
  const [enrichOnCollect, setEnrichOnCollect] = useState(true);
  return <Card className="p-5">
    <h2 className={heading}>采集新岗位</h2>
    <form className="mt-4 space-y-3" onSubmit={event => {
      event.preventDefault();
      const body = new FormData(event.currentTarget);
      body.set("keyword", String(body.get("keyword") ?? "").trim() || "Python");
      body.set("enrich_details", enrichOnCollect ? "true" : "false");
      onCollect(body);
    }}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="招聘平台">
          <select name="platform" className={control} value={platform} onChange={event => {
            setPlatform(event.target.value);
            if (event.target.value === "liepin" && employment === "full_time") setEmployment("");
          }}>{Object.entries(sourceNames).map(([key, label]) => <option value={key} key={key}>{label}</option>)}</select>
        </Field>
        <Field label="关键词"><input name="keyword" className={control} placeholder="如 Python 后端" /></Field>
        <Field label="省份">
          <select className={control} value={province} onChange={event => {
            const next = event.target.value as keyof typeof CITY_DATA;
            setProvince(next); setCity(CITY_DATA[next][0]);
          }}>{Object.keys(CITY_DATA).map(item => <option key={item}>{item}</option>)}</select>
        </Field>
        <Field label="城市">
          <select name="city" className={control} value={city} onChange={event => setCity(event.target.value)}>
            {CITY_DATA[province].map(item => <option key={item}>{item}</option>)}
          </select>
        </Field>
        <Field label="岗位类型">
          <select name="employment_type" value={employment} onChange={event => setEmployment(event.target.value)} className={control}>
            <option value="">全部</option><option value="full_time" disabled={platform === "liepin"}>全职</option>
            <option value="internship">实习</option>
          </select>
        </Field>
        <Field label="采集页数"><input name="pages" type="number" min="1" max="10" defaultValue="3" required className={control} /></Field>
      </div>
      {platform === "liepin" && <p className={note}>猎聘按关键词和城市采集，实习分类以可识别的岗位信息为准。</p>}
      <label className="flex items-center gap-2 text-sm text-zinc-700 dark:text-zinc-200">
        <input
          type="checkbox"
          className="accent-sky-600"
          checked={enrichOnCollect}
          onChange={event => setEnrichOnCollect(event.target.checked)}
        />
        <span>采集时同步补全完整 JD 与 HR 活跃度（复用已登录浏览器）</span>
      </label>
      <button className={btnCls()} disabled={busy}>开始采集入库</button>
    </form>
  </Card>;
}

export function ResumeCard({ items, selected, onSelect, onUpload, onDelete, onScore, onReport, busy, count, missingJdCount = 0, report }: {
  items: Resume[]; selected: string; onSelect: (id: string) => void;
  onUpload: (file: File) => void; onDelete: () => void; onScore: (enrich: boolean) => void;
  onReport: () => void; busy: boolean; count: number; missingJdCount?: number; report: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [enrich, setEnrich] = useState(false);
  const [dragging, setDragging] = useState(false);
  const blockedByMissingJd = !enrich && missingJdCount > 0;
  return <Card className="p-5">
    <h2 className={heading}>简历匹配</h2>
    <div className="mt-4 space-y-3">
      <div className="grid grid-cols-[1fr_auto] items-end gap-2">
        <Field label="评分简历"><select className={control} value={selected} onChange={event => onSelect(event.target.value)}>
          <option value="">请选择简历</option>{items.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></Field>
        <button type="button" disabled={busy || !selected} className={btnCls("secondary")} onClick={onDelete}>删除简历</button>
      </div>
      <input hidden ref={input} type="file" accept=".pdf,.docx,.txt" onChange={event => {
        const file = event.target.files?.[0];
        if (file) onUpload(file);
        event.target.value = "";
      }} />
      <button type="button" disabled={busy} aria-label="上传新简历"
        className={"w-full rounded-xl border border-dashed px-4 py-3 text-sm focus-visible:ring-2 focus-visible:ring-sky-500 " +
          (dragging ? "border-sky-600 bg-sky-100 text-sky-800" : "border-slate-400 text-slate-700 hover:bg-sky-50 dark:text-slate-200 dark:hover:bg-slate-800")}
        onClick={() => input.current?.click()} onDragOver={event => { event.preventDefault(); if (!busy) setDragging(true); }}
        onDragLeave={() => setDragging(false)} onDrop={event => {
          event.preventDefault(); setDragging(false);
          const file = event.dataTransfer.files[0];
          if (file && !busy) onUpload(file);
        }}>点击或拖拽上传 PDF、DOCX、TXT</button>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" className="accent-sky-600" checked={enrich} onChange={event => setEnrich(event.target.checked)} />
        评分前补全 JD（仅允许基于完整 JD 正文评分）
      </label>
      {blockedByMissingJd && (
        <p className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200">
          所选岗位中有 {missingJdCount} 个缺少完整 JD 正文，已禁止评分。请先补全 JD，或勾选上方「评分前补全 JD」。
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        <button type="button" className={btnCls()} disabled={busy || !count || !selected || blockedByMissingJd} onClick={() => onScore(enrich)}>
          AI 匹配评分（已选 {count} 个）
        </button>
        {report && <button type="button" className={btnCls("secondary")} onClick={onReport}>查看分析报告</button>}
      </div>
    </div>
  </Card>;
}

export function Filters({ values, update, onFilter, onReset, disabled }: {
  values: JobFilters; update: (key: keyof JobFilters, value: string) => void;
  onFilter: () => void; onReset: () => void; disabled: boolean;
}) {
  const inputProps = (name: keyof JobFilters) => ({
    className: control, value: values[name],
    onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => update(name, event.target.value),
  });
  const fields = [
    ["keyword", "关键词或要求"], ["company", "公司"], ["city", "城市"],
  ] as const;
  const lists = [
    ["platform", "岗位来源", sourceNames],
    ["employment_type", "岗位类型", employmentNames],
    ["score_status", "评分状态", { scored: "已评分", unscored: "未评分" }],
    ["delivery_status", "投递状态", { undelivered: "未投递", delivered: "已投递", unknown: "结果未知" }],
    ["hr_active", "HR 活跃度", { today: "今日 / 在线", "3d": "3日内活跃", "7d": "7日内活跃", "30d": "本月内活跃", unknown: "未获取" }],
  ] as const;
  return <form className="space-y-4" onSubmit={event => { event.preventDefault(); onFilter(); }}>
    <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
      {fields.map(([key, label]) => <Field key={key} label={label}><input {...inputProps(key)} /></Field>)}
      {lists.map(([key, label, choices]) => <Field key={key} label={label}>
        <select {...inputProps(key)}><Options values={choices} /></select>
      </Field>)}
      <div className="flex items-end gap-2">
        <button className={btnCls()} disabled={disabled}>筛选</button>
        <button type="button" className={btnCls("secondary")} disabled={disabled} onClick={onReset}>重置</button>
      </div>
    </div>
    <details className="border-t border-sky-100 pt-3 dark:border-slate-700">
      <summary className="cursor-pointer text-sm font-medium text-sky-800 dark:text-sky-200">排除规则与薪资条件</summary>
      <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-3">
        {([["exclude_companies", "排除公司"], ["exclude_titles", "排除职位词"], ["exclude_recruiters", "排除招聘者"]] as const)
          .map(([key, label]) => <Field key={key} label={label}><input {...inputProps(key)} placeholder="多个用逗号分隔" /></Field>)}
        <Field label="月薪下限（元）"><input type="number" min="0" step="any" {...inputProps("min_monthly_salary")} /></Field>
        <Field label="信息缺失时"><select {...inputProps("unknown_policy")}>
          <option value="keep">保留岗位</option><option value="exclude">排除岗位</option>
        </select></Field>
      </div>
    </details>
  </form>;
}
