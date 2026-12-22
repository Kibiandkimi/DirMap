export type Pixel = [number, number];
export interface Control {
  id: string; label: string; pixel: Pixel; radiusPx: number; required: boolean;
  role?: 'control' | 'start' | 'finish' | 'start_finish';
  state: 'candidate' | 'accepted' | 'rejected'; calibrated?: boolean; lnglat?: Pixel | null;
  approachPixel?: Pixel | null; serviceBaseSec: number; servicePerPersonSec: number;
  surfaceId?: string | null;
  confidence?: number;
}
export interface TerrainEdit { kind: 'open' | 'close'; pixels: Pixel[]; radiusPx: number; cost?: number; surfaceId?: string; separateGround?: boolean }
export interface Surface { id: string; label: string; level: number; accepted?: boolean }
export interface Portal { id: string; label: string; fromSurface: string; toSurface: string; pixel: Pixel;
  radiusPx: number; lengthM: number; costFactor: number; accepted: boolean }
export interface Anchor { pixel: Pixel; lnglat: Pixel; purpose: 'fit' | 'validation' }
export interface SheetPhoto {
  id: string; label: string | null; controlId?: string | null; pixelBox: [number, number, number, number];
  labelSource: 'unread' | 'tesseract' | 'sheet_glyphs' | 'elimination' | 'manual'; confidence?: number;
}
export interface MapContour { id: string; pixels: Pixel[]; closed: boolean; lengthPx: number; heightM: number | null }
export type ContourHeightReference = 'reference' | 'relative';
export interface AutomaticContours { schema: string; trackId: string | null; used: number; pending: number; registrationStamp: string; enabled?: boolean; sharedFrom?: string }
export interface ContourReport { assetId: string; version: number; revision: number; intervalM?: number | null;
  heightReference: ContourHeightReference; automatic?: AutomaticContours; contributionStale?: boolean;
  contours: (MapContour & { calibrated: boolean; automaticallyUsed?: boolean; suggestedHeightM: number | null; suggestionSpreadM: number | null;
    referenceCoverage: number; referenceSamples: number })[] }
/** A distinct place a refused registration still fitted, for the teacher to choose. */
export interface OfferedPlace { id: string; support: number | null; method: string; p95ErrorM: number | null; thinValidation: boolean; approximate?: boolean; extent: number[]; preview: string }
export interface MapState {
  assetId: string; processed?: boolean; name: string; width: number; height: number; version: number;
  sourceHash: string;
  artifacts?: Record<string, string>;
  registrationStale?: boolean;
  terrainSchema?: string;
  terrainStale?: boolean;
  sourceImage?: { encodedSize: Pixel; orientedSourceSize: Pixel; workingSize: Pixel; resized: boolean; exifOrientation: number; decoderReduction: number; pixelFrame: string; workingToSource: number[][]; autoRotationDeg?: number; photoEnhanced?: boolean; sourceFormat?: string };
  controls: Control[]; edits: TerrainEdit[]; extent?: number[]; reviewed: boolean;
  sheetPhotos?: SheetPhoto[];
  overlayScope?: 'full-sheet';
  contours?: MapContour[]; automaticContours?: AutomaticContours;
  contourRevision?: number;
  surfaces?: Surface[]; portals?: Portal[];
  terrainFeatures?: { kind: 'stairs' | 'lower_level'; polygon: Pixel[]; visibleTreadCells?: number; traversableTreadLines?: number }[];
  registration: { affine: number[][]; source: Pixel[]; target: Pixel[]; triangles: number[][] } | null;
  quality: { state: string; method: string; fitCount: number; validationCount: number; medianErrorM: number | null; p95ErrorM: number | null; inheritedGeographicP95M?: number; validationScope: string; baseAssetId?: string; leaveOneOut?: boolean; poseSupport?: { value: number; margin: number }; chosenPlace?: { id: string; support: number | null; offered: number } } | null;
  failures?: string[];
  registrationCandidates?: OfferedPlace[];
  warnings: string[]; statistics: { buildingCandidates: number; waterCandidates: number; controlCandidates: number; forbiddenPixelFraction: number; staircaseCandidates?: number; lowerLevelHatchingPixels?: number };
  frame: { crs: string; origin: Pixel };
}
export interface Route {
  teamId: string; people: number; controlIds: string[]; geometry: Pixel[]; localGeometry: Pixel[];
  distanceM: number; travelSec: number; serviceSec: number; waitSec?: number; durationSec: number; departureSec: number; finishSec: number;
  stops?: { controlId: string; arrivalSec: number; serviceSec: number; readySec: number; departureSec: number; waitSec: number; rendezvous: boolean }[];
  legs?: { fromId: string; toId: string; startIndex: number; endIndex: number; distanceM: number }[];
  surfaceSections?: { surfaceId: string; label: string; level: number; startIndex: number; endIndex: number }[];
  transitions?: { portalId: string; label: string; fromSurface: string; toSurface: string; index: number; lnglat: Pixel; lengthM: number; travelWeightM: number }[];
  elevation?: { modelRevision: string; coverageFraction: number; knownDistanceM: number; unknownDistanceM: number;
    ascentM: number | null; descentM: number | null; estimated: boolean;
    profile: { distanceM: number; heightM: number | null }[] };
  speedLearning?: { enabled: boolean; mode: 'foot' | 'walk' | 'run'; modelRevision: string; coverageFraction: number;
    learnedDistanceM: number; fallbackDistanceM: number; gradeLearned: boolean; gradeTransferred?: boolean; movingTimeOnly: boolean;
    status: 'learned' | 'insufficient_data' };
}
export interface TeamProgress {
  teamId: string; completed: string[]; checkIns: Record<string, number>; departed: string[]; finished: boolean; reportedAt: number | null;
  arrived?: boolean; arrivedAt?: number | null;
}
export interface ClassProgress { teams: TeamProgress[]; serverTime: number }
export interface Plan {
  id: string; status: string; routes: Route[]; version: number; graphHash: string; draft: boolean;
  assetId?: string; routingSchema?: string; request?: PlanRequest;
  unresolved?: { id: string; message: string; candidates?: ApproachChoice[] }[];
  approaches?: Approach[];
  movedEndpoints?: { id: string; offsetM: number; message: string }[];
  coverage?: { mode: string; mandatoryControlIds: string[]; mandatoryOrder: boolean; sharedControlIds: string[]; synchronization?: string; rendezvousControlIds?: string[] };
  rendezvous?: { controlId: string; allArrivedSec: number; departureSec: number }[];
  proof?: { algorithm: string; globalOptimalityProven: boolean; scope: string; elapsedSec: number; objectiveValue: number[] };
  teamRecommendation?: TeamRecommendation;
  surfaces?: Surface[]; targetSurfaces?: Record<string, string>;
  continuation?: { id: string; token: string; version: number };
  elevationSnapshot?: { enabled: boolean; revision: string; models: { artifact: string; frame: { origin: Pixel }; origin: Pixel; spacingM: number; columns: number; rows: number; bbox?: number[]; minHeightM?: number | null; maxHeightM?: number | null }[] };
  refinement?: { sourcePlanId: string; budgetSec: number; before: PlanMetrics; after: PlanMetrics;
    improved: boolean; attempted: boolean; round: number };
}
export interface PlanMetrics { latestFinishSec: number; totalFinishSec: number; totalDistanceM: number; totalWaitSec: number }
export interface PlanRequest {
  assetId: string; version: number; controlIds: string[]; startPixel: Pixel; finishPixel: Pixel;
  startSurfaceId?: string | null; finishSurfaceId?: string | null;
  mode: string; objective: string; mandatoryControlIds?: string[]; mandatoryOrder?: boolean;
  customRoutes?: { teamId: string; controlIds: string[] }[];
  teams: { id: string; people: number; speedMps: number; departureSec?: number }[];
  timeLimitSec: number;
  useElevation?: boolean;
  useLearnedSpeed?: boolean;
  travelMode?: 'foot' | 'walk' | 'run';
  legend?: LegendRule[];
}
/** One kind of ground re-costed or closed for a single calculation. */
export interface LegendRule { classId: string; factor?: number; forbidden?: boolean }
export interface LegendClass {
  id: string; label: string; symbol?: string; color: string; adjustable: boolean; pixels: number;
  defaultFactor?: number; share?: number; areaM2?: number;
  /** What recordings say about this class; `validated` ones are the starting value of plans that learn from tracks. */
  learned?: { status: 'validated' | 'confirms_map' | 'not_validated' | 'insufficient_data'; factor: number | null;
    windows: number; tracks: number; regions: number; defaultFactor: number };
}
export interface LegendTable { schema: string; minFactor: number; maxFactor: number; classes: LegendClass[]; editedPixels: number }
export interface AutoTeamRequest extends Omit<PlanRequest, 'teams' | 'customRoutes'> {
  totalPeople: number; minPeoplePerTeam: number; maxTeams: number; speedMps: number;
  staggerSec: number; targetGainFraction: number;
}
export interface TeamRecommendation {
  comparisonId?: string; comparisonToken?: string; comparisonVersion?: number;
  selectedCount?: number; selectionMode?: 'automatic' | 'teacher';
  refinedCounts?: number[];
  recommendedCount: number; bestMetricCount: number; metric: 'latestFinishSec' | 'totalFinishSec' | 'totalDistanceM';
  baselineValue: number; bestValue: number; recommendedValue: number; targetGainFraction: number;
  retainedGainFraction: number; gainPercent: number; noMeaningfulGain: boolean;
  allCountsCompared: boolean; allCountsOptimalityProven: boolean; evaluatedCounts: number[];
  sourceRequest: AutoTeamRequest; method: string; elapsedSec: number; scope: string;
  candidates: { teamCount: number; teamSizes: number[]; latestFinishSec: number; totalFinishSec: number;
    totalDistanceM: number; totalWaitSec: number; gainPercent: number; marginalGain: number;
    retainedGainFraction: number; recommended: boolean; status: string; optimalityProven: boolean }[];
}
export interface Job<T = unknown> {
  id: string; kind: string; assetId: string; state: 'queued' | 'running' | 'succeeded' | 'failed';
  progress: number; message?: string; workerName?: string; createdAt: number; recovered?: boolean; attempts: number; result?: T;
  error?: string; cancelled?: boolean; cancelRequested?: boolean; resultPruned?: boolean;
}
export interface Approach {
  controlId: string; targetPixel: Pixel; pixel: Pixel; method: string;
  automatic: boolean; offsetM: number; lnglat: Pixel; targetLnglat: Pixel;
  surfaceId?: string;
  // No rule could place this arrival: it is the nearest reachable ground.
  estimated?: boolean; reason?: string; choices?: ApproachChoice[];
}
export interface ApproachChoice { pixel: Pixel; offsetM: number; bearingDeg: number; direction: string; surfaceId: string }
export interface Site {
  id: string; name: string; shortName?: string; origin: Pixel; bbox: [number, number, number, number];
  builtin: boolean; status: 'ready' | 'pending' | 'fetching' | 'failed'; featureCount?: number; retrievedAt?: number; error?: string | null;
}
export interface Catalog { maps: { id: string; name: string; filename: string; sha256?: string; processed: boolean; version?: number | null; controls: number | null;
  siteId: string; builtin?: boolean;
  courseDefaults?: { mode: string; mandatoryLabels: string[]; mandatoryOrder: boolean; description?: string } | null }[];
  legends: { name: string; url: string }[]; sites: Site[] }
export interface AccountState {
  user: { id: string; username: string; createdAt: number; ownsOriginalWorkbench: boolean } | null;
  original: { claimed: boolean; tokenRequired: boolean; hasData: boolean | null };
}
export interface GroupMember {
  id: string; name: string; teamId: string | null; color: number; host: boolean; online: boolean; seenAt: number;
  sharing: boolean; helpAt: number | null;
  position: { lnglat: Pixel; accuracyM: number; headingDeg: number | null; at: number } | null;
}
export interface GroupMessage { seq: number; memberId: string; name?: string; kind: 'text' | 'pin' | 'help' | 'resolved'; text: string | null; at: number; lnglat: Pixel | null }
export interface GroupInfo { id: string; code: string; title: string; releaseId: string | null; center: Pixel | null; createdAt: number; expiresAt: number; locked: boolean }
export interface GroupState { group: GroupInfo; me: string; members: GroupMember[]; messages: GroupMessage[]; serverTime: number; photoCount?: number; photoRevision?: string }

export function localScales(origin: Pixel): Pixel {
  const phi = origin[1] * Math.PI / 180, e = .00669437999014;
  const n = 6378137 / Math.sqrt(1 - e * Math.sin(phi) ** 2);
  const m = 6378137 * (1 - e) / (1 - e * Math.sin(phi) ** 2) ** 1.5;
  return [n * Math.cos(phi) * Math.PI / 180, m * Math.PI / 180];
}

export function interpolate(point: Pixel, source: Pixel[], target: Pixel[], triangles: number[][]): Pixel | null {
  for (const ids of triangles) {
    const [a, b, c] = ids.map(i => source[i]);
    const determinant = (a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1]);
    if (Math.abs(determinant) < 1e-10) continue;
    const u = ((point[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (point[1] - c[1])) / determinant;
    const v = ((a[0] - c[0]) * (point[1] - c[1]) - (point[0] - c[0]) * (a[1] - c[1])) / determinant;
    if (u < -1e-7 || v < -1e-7 || u + v > 1 + 1e-7) continue;
    const [p, q, r] = ids.map(i => target[i]);
    return [u * p[0] + v * q[0] + (1 - u - v) * r[0], u * p[1] + v * q[1] + (1 - u - v) * r[1]];
  }
  return null;
}

export function pixelToLngLat(pixel: Pixel, state: MapState): Pixel | null {
  if (!state.registration) return null;
  const r = state.registration, xy = interpolate(pixel, r.source, r.target, r.triangles);
  const scale = localScales(state.frame.origin);
  return xy ? [state.frame.origin[0] + xy[0] / scale[0], state.frame.origin[1] + xy[1] / scale[1]] : null;
}

export function lngLatToPixel(lnglat: Pixel, state: MapState): Pixel | null {
  if (!state.registration) return null;
  const scale = localScales(state.frame.origin);
  const xy: Pixel = [(lnglat[0] - state.frame.origin[0]) * scale[0], (lnglat[1] - state.frame.origin[1]) * scale[1]];
  const r = state.registration;
  return interpolate(xy, r.target, r.source, r.triangles);
}

export const escapeHtml = (text: unknown) => String(text ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]!));
