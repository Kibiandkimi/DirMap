// The order of the contribution list. The stored catalogue keeps upload
// order; sorting is a matter of display only.
export type TrackSort = 'time' | 'name' | 'activity' | 'owner';
export const trackSorts: Record<TrackSort, string> = { time: '时间', name: '名称', activity: '活动类型', owner: '贡献者' };
interface Sortable { id: string; kind?: string; name: string; ownerName: string; activity?: string; createdAt: number; recordedAt?: number | null }

const activityRank: Record<string, number> = { walk: 0, run: 0, foot: 0, bicycle: 1, auto: 2, exclude: 3 };
// When it was walked; an untimed record and printed contours only know when they arrived.
export const trackTime = (track: Sortable) => track.recordedAt ?? track.createdAt;

/** Recordings first and map contours after them, each newest first unless another key is chosen. */
export function orderTracks<T extends Sortable>(tracks: T[], sort: TrackSort = 'time'): T[] {
  const text = (a: string, b: string) => a.localeCompare(b, 'zh-CN', { numeric: true });
  const key = (a: T, b: T) => sort === 'name' ? text(a.name, b.name) : sort === 'owner' ? text(a.ownerName, b.ownerName)
    : sort === 'activity' ? (activityRank[a.activity ?? 'auto'] ?? 2) - (activityRank[b.activity ?? 'auto'] ?? 2) : 0;
  return [...tracks].sort((a, b) => Number(a.kind === 'contours') - Number(b.kind === 'contours') || key(a, b)
    || trackTime(b) - trackTime(a) || text(a.name, b.name) || (a.id < b.id ? -1 : 1));
}
