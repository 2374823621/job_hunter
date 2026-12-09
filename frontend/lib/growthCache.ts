"use client";

type GrowthCacheEntry = {
  token: string;
  data: unknown;
};

let growthCache: GrowthCacheEntry | null = null;

export function getGrowthCache<T>(token: string | null): T | null {
  if (!token) return null;
  if (!growthCache || growthCache.token !== token) return null;
  return growthCache.data as T;
}

export function setGrowthCache<T>(token: string | null, data: T): void {
  if (!token) {
    growthCache = null;
    return;
  }
  growthCache = { token, data };
}

export function invalidateGrowthCache(): void {
  growthCache = null;
  if (typeof window !== "undefined") {
    window.dispatchEvent(new Event("fa-growth-invalidated"));
  }
}
