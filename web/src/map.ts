import Map from 'ol/Map.js';
import View from 'ol/View.js';
import TileLayer from 'ol/layer/Tile.js';
import ImageLayer from 'ol/layer/Image.js';
import VectorLayer from 'ol/layer/Vector.js';
import OSM from 'ol/source/OSM.js';
import VectorSource from 'ol/source/Vector.js';
import ImageStatic from 'ol/source/ImageStatic.js';
import Feature from 'ol/Feature.js';
import Point from 'ol/geom/Point.js';
import LineString from 'ol/geom/LineString.js';
import Polygon from 'ol/geom/Polygon.js';
import CircleGeometry from 'ol/geom/Circle.js';
import GeoJSON from 'ol/format/GeoJSON.js';
import { Circle, Fill, Stroke, Style, Text } from 'ol/style.js';
import { fromLonLat, toLonLat, transformExtent } from 'ol/proj.js';
import { ScaleLine, defaults } from 'ol/control.js';
import type { Anchor, Approach, Control, MapState, Pixel, Route, Surface } from './types';
import type { HeadingSample } from './heading';
import { routeArrows } from './route-arrows';
import { cachedImageLoadFunction, mapAssetKey, mapImageUrl, releaseOverlayUrl } from './asset-cache';
import { mapAssetUrl } from './workbench';

export const teamColors = ['#ec693f', '#416edb', '#9370ca', '#159386', '#bb8426', '#d95492', '#56974e', '#a5513f', '#54869f', '#887760'];
const LOCATION = '#347fe5';
// Symbols drawn in screen pixels pointing north, as navigation apps draw
// them: a chevron inside the route line, and an arrow for the walker.
const CHEVRON = [[-3.4, -1.9], [0, 1.9], [3.4, -1.9]];
const WALKER = [[0, 12], [9, -9], [0, -4], [-9, -9], [0, 12]];
// The phone's heading is a beam fanning out from the location dot, fading.
const BEAM = [[10, 24, '4d'], [24, 38, '33'], [38, 52, '1a']] as const;
const BEAM_HALF_ANGLE = Math.PI / 6;

/** A pixel `shape` at `point`, turned clockwise by `rotation` and sized for
 * the view's `resolution`, so it turns and scales with the map. */
function placed(point: number[], shape: number[][], rotation: number, resolution: number) {
  const sin = Math.sin(rotation), cos = Math.cos(rotation);
  return shape.map(([x, y]) => [point[0] + (x * cos + y * sin) * resolution, point[1] + (y * cos - x * sin) * resolution]);
}
function beamBand(inner: number, outer: number) {
  const angles = Array.from({ length: 9 }, (_, i) => -BEAM_HALF_ANGLE + i * BEAM_HALF_ANGLE / 4);
  const ring = [...angles.map(a => [Math.sin(a) * outer, Math.cos(a) * outer]), ...angles.reverse().map(a => [Math.sin(a) * inner, Math.cos(a) * inner])];
  return [...ring, ring[0]];
}
/** Someone shown on the map: a group member or, for a teacher, a student. */
export interface MapPerson { id: string; lnglat: Pixel; label: string; color: string; accuracyM?: number | null; help?: boolean; self?: boolean; stale?: boolean }
export class CampusMap {
  private base = new TileLayer({ source: new OSM(), opacity: .65 });
  private referenceSource = new VectorSource({ attributions: '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap contributors</a>' });
  private routes = new VectorSource();
  private controls = new VectorSource();
  private controlsLayer = new VectorLayer({ source: this.controls, zIndex: 40 });
  private location = new VectorSource();
  private endpoints = new VectorSource();
  private approaches = new VectorSource();
  private fieldChecks = new VectorSource();
  private people = new VectorSource();
  private picks = new VectorSource();
  private anchorPoints = new VectorSource();
  private direction = new VectorSource();
  private arrowsVisible = true;
  private directionVisible = true;
  private heading: HeadingSample | null = null;
  private position: { point: number[]; fresh: boolean } | null = null;
  private walking = false;
  private overlays: ImageLayer<ImageStatic>[] = [];
  private overlayKeys: string[] = [];
  private terrain: ImageLayer<ImageStatic> | null = null;
  private terrainKey = '';
  private legendClass: ImageLayer<ImageStatic> | null = null;
  private legendClassKey = '';
  private elevation: ImageLayer<ImageStatic>[] = [];
  private placePreview: ImageLayer<ImageStatic> | null = null;
  private placePreviewKey = '';
  private elevationKey = '';
  map: Map;
  onClick: (lnglat: Pixel, controlId: string | null) => void = () => {};
  onDrag: () => void = () => {};

  constructor(target: HTMLElement) {
    const reference = new VectorLayer({ source: this.referenceSource, style: feature => {
      const kind = feature.get('kind');
      // Park greenery stays under paths and buildings drawn from the same data.
      if (kind === 'green') return new Style({ fill: new Fill({ color: '#dcebd0b3' }), zIndex: 0 });
      if (kind === 'waterway') return new Style({ stroke: new Stroke({ color: '#8cbdc9', width: 2 }), zIndex: 1 });
      if (kind === 'pitch') return new Style({ fill: new Fill({ color: '#e5ecd9' }), stroke: new Stroke({ color: '#bfccb4', width: .8 }), zIndex: 1 });
      if (kind === 'water') return new Style({ fill: new Fill({ color: '#b4dce5' }), stroke: new Stroke({ color: '#8cbdc9', width: 1 }), zIndex: 1 });
      if (kind === 'building') return new Style({ fill: new Fill({ color: '#d4dace' }), stroke: new Stroke({ color: '#adb8a9', width: .6 }), zIndex: 3 });
      const highway = feature.get('highway');
      return new Style({ stroke: new Stroke({ color: ['footway', 'path', 'steps'].includes(highway) ? '#cbd3c4' : '#fcfcf7', width: ['primary', 'secondary'].includes(highway) ? 6 : 2.4 }), zIndex: 2 });
    }});
    this.map = new Map({ target, layers: [this.base, reference,
      new VectorLayer({ source: this.routes, zIndex: 30 }), this.controlsLayer,
      new VectorLayer({ source: this.endpoints, zIndex: 45 }), new VectorLayer({ source: this.approaches, zIndex: 46 }),
      new VectorLayer({ source: this.fieldChecks, zIndex: 47 }),
      new VectorLayer({ source: this.people, zIndex: 48 }),
      new VectorLayer({ source: this.anchorPoints, zIndex: 49 }),
      // A fresh heading/fix must be visible even during a north-up animation
      // or a pinch gesture; these layers contain only the user's marker.
      new VectorLayer({ source: this.location, zIndex: 50, updateWhileAnimating: true, updateWhileInteracting: true }),
      new VectorLayer({ source: this.direction, zIndex: 51, updateWhileAnimating: true, updateWhileInteracting: true }),
      new VectorLayer({ source: this.picks, zIndex: 60 })],
      view: new View({ center: fromLonLat([113.9304, 22.535]), zoom: 16.2, minZoom: 13, maxZoom: 21, enableRotation: true }),
      controls: defaults({ rotate: false }).extend([new ScaleLine({ units: 'metric' })]) });
    this.map.on('singleclick', event => {
      const feature = this.map.forEachFeatureAtPixel(event.pixel, feature => feature, { hitTolerance: 9 });
      this.onClick(toLonLat(event.coordinate) as Pixel, feature?.get('controlId') ?? null);
    });
    this.map.on('pointerdrag', () => this.onDrag());
  }

  setReference(data: object) { this.referenceSource.clear(); this.referenceSource.addFeatures(new GeoJSON().readFeatures(data, { featureProjection: 'EPSG:3857' })); }
  setStandardMap(visible: boolean) { this.base.setVisible(visible); }
  setControls(controls: Control[], surfaces: Surface[] = []) {
    this.controls.clear();
    const labels = Object.fromEntries(surfaces.map(s => [s.id, s.label]));
    for (const c of controls) {
      if (!c.lnglat || c.state === 'rejected') continue;
      const feature = new Feature({ geometry: new Point(fromLonLat(c.lnglat)), controlId: c.id });
      const color = c.required ? '#9c3fa6' : '#798773';
      feature.setStyle(new Style({ image: new Circle({ radius: 12, fill: new Fill({ color: '#fffffff2' }), stroke: new Stroke({ color, width: 2.5, lineDash: c.state === 'candidate' ? [5, 2] : undefined }) }),
        text: new Text({ text: c.label.replace('待核', '?')+(c.surfaceId && c.surfaceId !== 'ground' ? ' · '+(labels[c.surfaceId] ?? '另层') : ''), font: '600 12px sans-serif', fill: new Fill({ color }), offsetY: -23, stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
      this.controls.addFeature(feature);
    }
  }
  setOverlays(states: MapState[], opacity: number, activeId: string) {
    const ordered = [...states]
      .filter(state => state.extent && state.registration && !state.registrationStale)
      .sort((a, b) => Number(a.assetId === activeId) - Number(b.assetId === activeId));
    const nextKeys = ordered.map(state => mapAssetKey(state, 'overlay.png'));
    if (nextKeys.length === this.overlayKeys.length && nextKeys.every((key, i) => key === this.overlayKeys[i])) {
      ordered.forEach((state, i) => {
        this.overlays[i].setOpacity(state.assetId === activeId ? opacity : opacity * .6);
        this.overlays[i].setVisible(!this.placePreview);
      });
      return;
    }
    const existing = new globalThis.Map<string, ImageLayer<ImageStatic>>(this.overlayKeys.map((key, i) => [key, this.overlays[i]] as const));
    for (const layer of this.overlays) this.map.removeLayer(layer);
    this.overlays = [];
    this.overlayKeys = [];
    ordered.forEach((state, i) => {
      const key = nextKeys[i];
      const targetOpacity = state.assetId === activeId ? opacity : opacity * .6;
      const reused = existing.get(key);
      const layer = reused ?? new ImageLayer({
        source: new ImageStatic({
          url: mapImageUrl(state, 'overlay.png'),
          imageExtent: state.extent!,
          projection: 'EPSG:3857',
          imageLoadFunction: cachedImageLoadFunction(key),
        }),
        opacity: targetOpacity,
        zIndex: 10,
        visible: !this.placePreview,
      });
      if (reused) { layer.setOpacity(targetOpacity); layer.setVisible(!this.placePreview); }
      this.overlays.push(layer); this.overlayKeys.push(key); this.map.addLayer(layer);
    });
  }
  setReleaseOverlay(id: string, extent: number[], opacity: number) {
    const layer = new ImageLayer({ source: new ImageStatic({ url: releaseOverlayUrl(id), imageExtent: extent, projection: 'EPSG:3857' }), opacity, zIndex: 10 });
    this.overlays.push(layer); this.overlayKeys.push(`release:${id}`); this.map.addLayer(layer); this.fit(extent);
  }
  /** Compare one candidate with the reference without mixing in an older fit. */
  setPlacePreview(url: string | null, extent: number[] = [], opacity = .6, cacheKey?: string) {
    const nextKey = url ? (cacheKey ?? url) : '';
    if (nextKey && nextKey === this.placePreviewKey && this.placePreview) {
      this.placePreview.setOpacity(opacity);
      this.fit(extent);
      return;
    }
    if (this.placePreview) this.map.removeLayer(this.placePreview);
    this.placePreviewKey = nextKey;
    this.placePreview = url ? new ImageLayer({
      source: new ImageStatic({
        url,
        imageExtent: extent,
        projection: 'EPSG:3857',
        ...(cacheKey ? { imageLoadFunction: cachedImageLoadFunction(cacheKey) } : {}),
      }),
      opacity,
      zIndex: 12,
    }) : null;
    for (const layer of this.overlays) layer.setVisible(!url);
    this.controlsLayer.setVisible(!url);
    if (this.placePreview) { this.map.addLayer(this.placePreview); this.fit(extent); }
  }
  setOpacity(opacity: number) { for (const layer of this.overlays) layer.setOpacity(opacity); this.placePreview?.setOpacity(opacity); }
  /** Coloured relief above the course map; its own opacity blends the two. */
  setElevation(images: { url: string; extent: number[] }[], opacity: number) {
    const key = JSON.stringify(images);
    if (key === this.elevationKey) { this.setElevationOpacity(opacity); return; }
    for (const layer of this.elevation) this.map.removeLayer(layer);
    this.elevationKey = key;
    this.elevation = images.map(image => new ImageLayer({ source: new ImageStatic({ url: image.url, imageExtent: image.extent, projection: 'EPSG:3857' }), opacity, zIndex: 15 }));
    for (const layer of this.elevation) this.map.addLayer(layer);
  }
  setElevationOpacity(opacity: number) { for (const layer of this.elevation) layer.setOpacity(opacity); }
  setTerrain(state: MapState | null, visible: boolean) {
    const nextKey = state?.extent && !state.registrationStale && visible ? mapAssetKey(state, 'terrain-warp.png') : '';
    if (nextKey === this.terrainKey) return;
    if (this.terrain) this.map.removeLayer(this.terrain);
    this.terrain = null;
    this.terrainKey = nextKey;
    if (!nextKey || !state?.extent) return;
    this.terrain = new ImageLayer({
      source: new ImageStatic({
        url: mapAssetUrl(state, 'terrain-warp.png'),
        imageExtent: state.extent,
        projection: 'EPSG:3857',
        imageLoadFunction: cachedImageLoadFunction(nextKey),
      }),
      opacity: .8,
      zIndex: 20,
    });
    this.map.addLayer(this.terrain);
  }
  /** One legend class of the sheet in a colour no class is printed in. */
  setLegendClass(state: MapState | null, classId: string | null) {
    const name = classId ? `legend/${encodeURIComponent(classId)}.png` : '';
    const nextKey = state?.extent && !state.registrationStale && name ? mapAssetKey(state, name) : '';
    if (nextKey === this.legendClassKey) return;
    if (this.legendClass) this.map.removeLayer(this.legendClass);
    this.legendClass = null;
    this.legendClassKey = nextKey;
    if (!nextKey || !state?.extent) return;
    this.legendClass = new ImageLayer({
      source: new ImageStatic({
        url: mapAssetUrl(state, name),
        imageExtent: state.extent,
        projection: 'EPSG:3857',
        imageLoadFunction: cachedImageLoadFunction(nextKey),
      }),
      opacity: .75,
      zIndex: 21,
    });
    this.map.addLayer(this.legendClass);
  }
  setRoutes(routes: Route[], selected: string | null = null) {
    this.routes.clear();
    routes.forEach((route, i) => {
      if (selected && route.teamId !== selected) return;
      const sections = route.surfaceSections ?? [{ surfaceId: 'ground', level: 0, startIndex: 0, endIndex: route.geometry.length-1 }];
      for (const section of sections) {
        const points = route.geometry.slice(section.startIndex, section.endIndex+1);
        if (points.length < 2) continue;
        const feature = new Feature(new LineString(points.map(p => fromLonLat(p))));
        const color = teamColors[i % teamColors.length];
        const lines = [new Style({ stroke: new Stroke({ color: '#ffffffe6', width: 10 }) }), new Style({ stroke: new Stroke({ color, width: 6, lineDash: section.surfaceId === 'ground' ? undefined : section.level < 0 ? [4, 7] : [14, 6] }) })];
        let lastResolution = 0, arrows: Style[] = [];
        feature.set('routeSection', true);
        feature.setStyle((_feature, resolution) => {
          if (!this.arrowsVisible) return lines;
          if (resolution !== lastResolution) {
            lastResolution = resolution;
            arrows = routeArrows(feature.getGeometry()!.getCoordinates(), resolution * 72).map(arrow => new Style({
              geometry: new LineString(placed(arrow.point, CHEVRON, arrow.rotation, resolution)), zIndex: 1,
              stroke: new Stroke({ color: '#fff', width: 2.2, lineCap: 'round', lineJoin: 'round' }),
            }));
          }
          return [...lines, ...arrows];
        });
        this.routes.addFeature(feature);
      }
      for (const transition of route.transitions ?? []) {
        const marker = new Feature(new Point(fromLonLat(transition.lnglat)));
        marker.setStyle(new Style({ image: new Circle({ radius: 7, fill: new Fill({ color: '#fff' }), stroke: new Stroke({ color: teamColors[i % teamColors.length], width: 2 }) }), text: new Text({ text: transition.label, offsetY: 16, font: '11px sans-serif', fill: new Fill({ color: '#244d3b' }), stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
        this.routes.addFeature(marker);
      }
    });
  }
  setRouteArrows(visible: boolean) { this.arrowsVisible = visible; this.routes.changed(); }
  setDirectionVisible(visible: boolean) { this.directionVisible = visible; this.drawDirection(); }
  setLocationHeading(sample: HeadingSample | null) {
    const next = sample && Number.isFinite(sample.degrees) ? sample : null;
    const unchanged = next?.degrees === this.heading?.degrees && next?.source === this.heading?.source && next?.reference === this.heading?.reference;
    this.heading = next;
    if (!unchanged) this.drawDirection();
  }
  private drawDirection() {
    const walking = this.directionVisible && this.heading?.source === 'course' && !!this.position?.fresh;
    if (walking !== this.walking) { this.walking = walking; this.location.changed(); }
    if (!this.directionVisible || !this.heading || !this.position?.fresh) {
      // Sensors report missing headings at 20 Hz. Clearing even an empty
      // source invalidates OpenLayers and redraws the whole map every time.
      if (!this.direction.isEmpty()) this.direction.clear();
      return;
    }
    this.direction.clear();
    const point = this.position.point, sample = this.heading, angle = sample.degrees * Math.PI / 180;
    const marker = new Feature(new Point(point));
    marker.set('source', sample.source);
    // Facing (compass) shows as a beam behind the dot; walking (GPS course)
    // turns the dot into an arrow. The layer panel explains both.
    marker.setStyle((_feature, resolution) => sample.source === 'course'
      ? [new Style({ geometry: new Polygon([placed(point, WALKER, angle, resolution)]), fill: new Fill({ color: LOCATION }), stroke: new Stroke({ color: '#fff', width: 2.5, lineJoin: 'round' }) })]
      : BEAM.map(([inner, outer, alpha]) => new Style({ geometry: new Polygon([placed(point, beamBand(inner, outer), angle, resolution)]), fill: new Fill({ color: LOCATION + alpha }) })));
    this.direction.addFeature(marker);
  }
  setPickPreview(lnglat: Pixel | null, label = '待确认', valid = true) {
    this.picks.clear();
    if (!lnglat) return;
    const color = valid ? '#e35e22' : '#c32c30';
    const feature = new Feature(new Point(fromLonLat(lnglat)));
    feature.setStyle(new Style({ image: new Circle({ radius: 11, fill: new Fill({ color: '#ffffff88' }), stroke: new Stroke({ color, width: 3 }) }),
      text: new Text({ text: `＋ ${label}`, offsetY: -24, font: 'bold 13px sans-serif', fill: new Fill({ color }), stroke: new Stroke({ color: '#fff', width: 4 }) }) }));
    this.picks.addFeature(feature);
  }
  setAnchors(anchors: Anchor[]) {
    this.anchorPoints.clear();
    anchors.forEach((anchor, i) => {
      const color = anchor.purpose === 'fit' ? '#126b93' : '#a26d13';
      const feature = new Feature(new Point(fromLonLat(anchor.lnglat)));
      feature.setStyle(new Style({ image: new Circle({ radius: 6, fill: new Fill({ color }), stroke: new Stroke({ color: '#fff', width: 2 }) }),
        text: new Text({ text: `${anchor.purpose === 'fit' ? '拟合' : '核查'} ${i + 1}`, offsetY: -17, font: '12px sans-serif', fill: new Fill({ color }), stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
      this.anchorPoints.addFeature(feature);
    });
  }
  setApproaches(approaches: Approach[]) {
    this.approaches.clear();
    for (const a of approaches) {
      if (a.offsetM < .1) continue;
      const feature = new Feature({ geometry: new Point(fromLonLat(a.lnglat)), controlId: a.controlId });
      feature.setStyle(new Style({ image: new Circle({ radius: 5, fill: new Fill({ color: '#e58824' }), stroke: new Stroke({ color: '#fff', width: 2 }) }),
        text: new Text({ text: a.estimated ? '估计到访' : a.automatic ? '建议到访' : '到访', offsetY: 16, font: '11px sans-serif', fill: new Fill({ color: '#864809' }), stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
      this.approaches.addFeature(feature);
    }
  }
  /** GPS check points: a line from the registered position to the phone's
   * fix, coloured against the median/P95 thresholds, or grey if not counted. */
  setFieldChecks(checks: { lnglat: Pixel; predictedLnglat: Pixel | null; errorM: number | null; usable: boolean }[]) {
    this.fieldChecks.clear();
    for (const check of checks) {
      const colour = !check.usable || check.errorM === null ? '#8c968a' : check.errorM <= 3 ? '#2f8a4f' : check.errorM <= 8 ? '#d08a1f' : '#c9352f';
      if (check.predictedLnglat) {
        const line = new Feature(new LineString([fromLonLat(check.predictedLnglat), fromLonLat(check.lnglat)]));
        line.setStyle(new Style({ stroke: new Stroke({ color: colour, width: 2, lineDash: [4, 4] }) }));
        this.fieldChecks.addFeature(line);
      }
      const point = new Feature(new Point(fromLonLat(check.lnglat)));
      point.setStyle(new Style({ image: new Circle({ radius: 5, fill: new Fill({ color: colour }), stroke: new Stroke({ color: '#fff', width: 2 }) }),
        text: check.errorM === null ? undefined : new Text({ text: `${check.errorM.toFixed(1)} m`, offsetY: -14, font: '11px sans-serif', fill: new Fill({ color: colour }), stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
      this.fieldChecks.addFeature(point);
    }
  }
  setEndpoint(name: 'start' | 'finish', lnglat: Pixel | null) {
    const previous = this.endpoints.getFeatureById(name);
    if (previous) this.endpoints.removeFeature(previous);
    if (!lnglat) return;
    const feature = new Feature(new Point(fromLonLat(lnglat))); feature.setId(name);
    feature.setStyle(new Style({ image: new Circle({ radius: 10, fill: new Fill({ color: name === 'start' ? '#266b54' : '#253b30' }), stroke: new Stroke({ color: '#fff', width: 2 }) }),
      text: new Text({ text: name === 'start' ? '起' : '终', fill: new Fill({ color: '#fff' }), font: 'bold 11px sans-serif' }) }));
    this.endpoints.addFeature(feature);
  }
  setLocation(position: GeolocationPosition, follow: boolean, fresh = true) {
    this.location.clear();
    const color = fresh ? LOCATION : '#7b858e';
    const coords: Pixel = [position.coords.longitude, position.coords.latitude], point = fromLonLat(coords);
    const accuracy = new Feature(new CircleGeometry(point, position.coords.accuracy / Math.cos(coords[1] * Math.PI / 180)));
    accuracy.setStyle(new Style({ fill: new Fill({ color: color + '20' }), stroke: new Stroke({ color: color + '50', width: 1 }) }));
    const dot = new Feature(new Point(point));
    const dotStyle = new Style({ image: new Circle({ radius: 7, fill: new Fill({ color }), stroke: new Stroke({ color: '#fff', width: 3 }) }) });
    dot.setStyle(() => this.walking ? undefined : dotStyle);
    this.location.addFeatures([accuracy, dot]);
    this.position = { point, fresh }; this.drawDirection();
    if (follow) this.map.getView().setCenter(point);
  }
  /** Group members and meeting pins; people without a fix are not drawn. */
  setPeople(people: MapPerson[], pins: { lnglat: Pixel; label: string }[] = []) {
    this.people.clear();
    for (const pin of pins) {
      const feature = new Feature(new Point(fromLonLat(pin.lnglat)));
      feature.setStyle(new Style({ image: new Circle({ radius: 9, fill: new Fill({ color: '#f5c542' }), stroke: new Stroke({ color: '#5b4300', width: 2 }) }),
        text: new Text({ text: `⚑ ${pin.label}`, offsetY: -19, font: '600 12px sans-serif', fill: new Fill({ color: '#5b4300' }), stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
      this.people.addFeature(feature);
    }
    for (const person of people) {
      const point = fromLonLat(person.lnglat), styles: Style[] = [];
      if (person.accuracyM && person.accuracyM > 8 && !person.self) {
        const halo = new Feature(new CircleGeometry(point, person.accuracyM / Math.cos(person.lnglat[1] * Math.PI / 180)));
        halo.setStyle(new Style({ fill: new Fill({ color: person.color + '18' }) }));
        this.people.addFeature(halo);
      }
      if (person.help) styles.push(new Style({ image: new Circle({ radius: 15, fill: new Fill({ color: '#d92d2033' }), stroke: new Stroke({ color: '#d92d20', width: 3 }) }) }));
      styles.push(new Style({ image: new Circle({ radius: person.self ? 6 : 8, fill: new Fill({ color: person.stale ? '#9aa39b' : person.color }), stroke: new Stroke({ color: '#fff', width: 2.5 }) }),
        text: person.self ? undefined : new Text({ text: person.help ? `${person.label} · 求助` : person.label, offsetY: 18, font: '600 12px sans-serif',
          fill: new Fill({ color: person.help ? '#b42318' : '#203a2e' }), stroke: new Stroke({ color: '#fff', width: 3 }) }) }));
      const feature = new Feature({ geometry: new Point(point), personId: person.id });
      feature.setStyle(styles);
      this.people.addFeature(feature);
    }
  }
  centerOn(lnglat: Pixel) { this.map.getView().animate({ center: fromLonLat(lnglat), duration: 300 }); }
  /** Fit a place's [west, south, east, north] range. */
  fitBounds(bbox: [number, number, number, number]) { this.fit(transformExtent(bbox, 'EPSG:4326', 'EPSG:3857')); }
  setHeading(degrees: number) { this.map.getView().setRotation(-degrees * Math.PI / 180); }
  northUp() { this.map.getView().animate({ rotation: 0, duration: 250 }); }
  fit(extent: number[]) { this.map.getView().fit(extent, { padding: [60, 60, 60, 60], duration: 400, maxZoom: 18 }); }
  destroy() { this.map.setTarget(undefined); }
}
