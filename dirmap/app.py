"""Run with: python -m uvicorn dirmap.app:app --port 8765."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager, suppress
import hashlib
import math
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import time
from typing import Annotated, Literal
import uuid

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from . import accounts, cluster, groups, images, photos, service, store, layers, memory, printing, progress, field_checks, sites, elevation, elevation_render, live_elevation, sheet, contours
from . import legend as legend_rules
from .geometry import Frame
from .graph import ROUTING_SCHEMA
from .jobs import JobQueue
from .reference import geojson
from .schedule import custom_sequences
from .team_planning import team_counts
from .vision import read_image

@asynccontextmanager
async def lifespan(app):
    memory.configure()
    queue = JobQueue(store.DATA, service.execute_job, maintenance=store.prune_history)
    app.state.jobs = queue
    queue.start()
    async def retain_groups():
        # The first pass waits too: tests that fix the clock start at once,
        # and a pass that had already read the real time would expire their
        # new groups.
        while True:
            await asyncio.sleep(60)
            try:
                await anyio.to_thread.run_sync(groups.prune)
                await anyio.to_thread.run_sync(live_elevation.prune)
            except Exception:
                logging.getLogger(__name__).exception('Group retention will retry in one minute')
    retention = asyncio.create_task(retain_groups())
    try:
        yield
    finally:
        retention.cancel()
        with suppress(asyncio.CancelledError):
            await retention
        await asyncio.to_thread(queue.close)


app = FastAPI(title='DirMap', version='0.1.0', lifespan=lifespan)
# Course packages are large JSON and the server's link to the class is slow;
# images are already compressed and stay as they are.
app.add_middleware(GZipMiddleware, minimum_size=1024)
Point = tuple[FiniteFloat, FiniteFloat]
MAX_UPLOADS = 30
# Anyone may register, so uploads stop well before the data disk fills.
MIN_FREE_BYTES = max(512, int(os.environ.get('DIRMAP_MIN_FREE_MIB', '2048')))*1024**2


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Team(Model):
    id: str = Field(min_length=1, max_length=50)
    people: int = Field(ge=1, le=500, strict=True)
    speedMps: FiniteFloat = Field(ge=.2, le=10)
    departureSec: FiniteFloat = Field(default=0, ge=0, le=86400)


class CustomRoute(Model):
    teamId: str = Field(min_length=1, max_length=50)
    controlIds: list[str] = Field(min_length=1, max_length=60)


class LegendRule(Model):
    """One legend class re-costed or closed for a single calculation."""
    classId: str = Field(min_length=1, max_length=20)
    factor: FiniteFloat | None = Field(default=None, ge=legend_rules.MIN_FACTOR, le=legend_rules.MAX_FACTOR)
    forbidden: bool = False

    @model_validator(mode='after')
    def one_setting(self):
        if self.forbidden == (self.factor is not None):
            raise ValueError('每个图例类别须填写通行系数，或设为禁行')
        return self


def plan_payload(request):
    """Stored and hashed form of a planning request: legend rules in canonical order."""
    payload = request.model_dump()
    payload['legend'] = legend_rules.normalise(payload['legend'], service.travel.learned_legend(payload['useLearnedSpeed']))
    return payload


class PlanRequest(Model):
    assetId: str
    version: int = Field(ge=1)
    controlIds: list[str] = Field(min_length=1, max_length=60)
    startPixel: Point
    finishPixel: Point
    startSurfaceId: str | None = Field(default=None, min_length=1, max_length=50)
    finishSurfaceId: str | None = Field(default=None, min_length=1, max_length=50)
    mode: Literal['all_visit', 'split_coverage', 'fixed_order', 'mixed_coverage', 'custom'] = 'all_visit'
    mandatoryControlIds: list[str] = Field(default_factory=list, max_length=60)
    mandatoryOrder: bool = False
    customRoutes: list[CustomRoute] = Field(default_factory=list, max_length=30)
    objective: Literal['min_max_finish_then_sum', 'min_total_time', 'min_distance'] = 'min_max_finish_then_sum'
    teams: list[Team] = Field(min_length=1, max_length=30)
    timeLimitSec: FiniteFloat = Field(default=5, ge=.1, le=30)
    useElevation: bool = True
    useLearnedSpeed: bool = True
    travelMode: Literal['foot', 'walk', 'run'] = 'foot'
    legend: list[LegendRule] = Field(default_factory=list, max_length=len(legend_rules.CLASSES))

    @model_validator(mode='after')
    def unique(self):
        legend_rules.normalise([rule.model_dump() for rule in self.legend])
        if len(set(self.controlIds)) != len(self.controlIds):
            raise ValueError('目标点不能重复')
        if len({t.id for t in self.teams}) != len(self.teams):
            raise ValueError('队伍编号不能重复')
        if len(set(self.mandatoryControlIds)) != len(self.mandatoryControlIds) or not set(self.mandatoryControlIds).issubset(self.controlIds):
            raise ValueError('每队必到点必须是已经选择的唯一目标')
        if self.mode == 'mixed_coverage' and not self.mandatoryControlIds:
            raise ValueError('混合模式至少需要一个每队必到点')
        if self.mode not in ('mixed_coverage', 'custom') and (self.mandatoryControlIds or self.mandatoryOrder):
            raise ValueError('集合点设置仅用于混合或自定义模式')
        if self.mode == 'custom':
            custom_sequences(self.controlIds, [t.id for t in self.teams],
                             [r.model_dump() for r in self.customRoutes], self.mandatoryControlIds, self.mandatoryOrder)
        elif self.customRoutes:
            raise ValueError('自定义路线仅用于自定义模式')
        return self


class AutoTeamRequest(Model):
    assetId: str
    version: int = Field(ge=1)
    controlIds: list[str] = Field(min_length=1, max_length=60)
    startPixel: Point
    finishPixel: Point
    startSurfaceId: str | None = Field(default=None, min_length=1, max_length=50)
    finishSurfaceId: str | None = Field(default=None, min_length=1, max_length=50)
    mode: Literal['all_visit', 'split_coverage', 'fixed_order', 'mixed_coverage'] = 'all_visit'
    mandatoryControlIds: list[str] = Field(default_factory=list, max_length=60)
    mandatoryOrder: bool = False
    objective: Literal['min_max_finish_then_sum', 'min_total_time', 'min_distance'] = 'min_max_finish_then_sum'
    useElevation: bool = True
    useLearnedSpeed: bool = True
    travelMode: Literal['foot', 'walk', 'run'] = 'foot'
    legend: list[LegendRule] = Field(default_factory=list, max_length=len(legend_rules.CLASSES))
    totalPeople: int = Field(ge=1, le=500, strict=True)
    minPeoplePerTeam: int = Field(default=2, ge=1, le=500, strict=True)
    maxTeams: int = Field(default=30, ge=1, le=30, strict=True)
    speedMps: FiniteFloat = Field(ge=.2, le=10)
    staggerSec: FiniteFloat = Field(default=0, ge=0, le=86400)
    targetGainFraction: FiniteFloat = Field(default=.9, ge=.5, le=1)
    timeLimitSec: FiniteFloat = Field(default=5, ge=.1, le=30)

    @model_validator(mode='after')
    def valid_course(self):
        data = self.model_dump()
        fields = {key: data[key] for key in ('assetId', 'version', 'controlIds', 'startPixel', 'finishPixel', 'startSurfaceId', 'finishSurfaceId',
                  'mode', 'mandatoryControlIds', 'mandatoryOrder', 'objective', 'timeLimitSec', 'legend')}
        PlanRequest(**fields, teams=[{'id': 'comparison', 'people': self.totalPeople, 'speedMps': self.speedMps}])
        team_counts(self.totalPeople, self.minPeoplePerTeam, self.maxTeams, len(self.controlIds), self.mode, self.staggerSec)
        return self


class TeamCountChoiceRequest(Model):
    assetId: str
    version: int = Field(ge=1)
    comparisonId: str = Field(pattern=r'^(?:[0-9a-f]{16}|[0-9a-f]{32})$')
    comparisonToken: str = Field(pattern=r'^[0-9a-f]{64}$')
    teamCount: int = Field(ge=1, le=30, strict=True)
    confirmPlanId: str | None = Field(default=None, pattern=r'^(?:[0-9a-f]{16}|[0-9a-f]{32})$')


class SavedPlanRequest(Model):
    assetId: str
    version: int = Field(ge=1)
    planId: str = Field(pattern=r'^(?:[0-9a-f]{16}|[0-9a-f]{32})$')


class RefinePlanRequest(SavedPlanRequest):
    timeLimitSec: FiniteFloat = Field(default=30, ge=.1, le=30)


class Control(Model):
    id: str = Field(min_length=1, max_length=50)
    label: str = Field(min_length=1, max_length=40)
    pixel: Point
    approachPixel: Point | None = None
    surfaceId: str | None = Field(default=None, min_length=1, max_length=50)
    radiusPx: FiniteFloat = Field(default=15, gt=0, le=200)
    required: bool = True
    role: Literal['control', 'start', 'finish', 'start_finish'] = 'control'
    serviceBaseSec: FiniteFloat = Field(default=5, ge=0, le=3600)
    servicePerPersonSec: FiniteFloat = Field(default=1, ge=0, le=300)
    state: Literal['candidate', 'accepted', 'rejected'] = 'candidate'

    @model_validator(mode='after')
    def reserved_id(self):
        if self.id in ('start', 'finish'):
            raise ValueError('start 和 finish 为路线端点保留标识，请使用其他点位标识')
        return self


class Edit(Model):
    kind: Literal['open', 'close']
    pixels: list[Point] = Field(min_length=1, max_length=2000)
    radiusPx: int = Field(default=6, ge=1, le=100)
    cost: FiniteFloat = Field(default=1, ge=1, le=10)
    surfaceId: str = Field(default='ground', min_length=1, max_length=50)
    separateGround: bool = False


class Surface(Model):
    id: str = Field(min_length=1, max_length=50, pattern=r'^[A-Za-z0-9_-]+$')
    label: str = Field(min_length=1, max_length=50)
    level: int = Field(ge=-20, le=20, strict=True)
    accepted: bool = False


class Portal(Model):
    id: str = Field(min_length=1, max_length=50, pattern=r'^[A-Za-z0-9_-]+$')
    label: str = Field(default='换层入口', min_length=1, max_length=50)
    fromSurface: str = Field(min_length=1, max_length=50)
    toSurface: str = Field(min_length=1, max_length=50)
    pixel: Point
    radiusPx: int = Field(default=8, ge=1, le=100)
    lengthM: FiniteFloat = Field(default=0, ge=0, le=1000)
    costFactor: FiniteFloat = Field(default=1, ge=1, le=10)
    accepted: bool = False


class StatePatch(Model):
    version: int
    controls: list[Control] | None = Field(default=None, max_length=120)
    edits: list[Edit] | None = Field(default=None, max_length=500)
    surfaces: list[Surface] | None = Field(default=None, max_length=16)
    portals: list[Portal] | None = Field(default=None, max_length=64)


class PhotoLabelPatch(Model):
    version: int
    label: str = Field(max_length=50)


class ContourHeight(Model):
    id: str = Field(pattern=r'^contour-[0-9a-f]{12}$')
    heightM: FiniteFloat = Field(ge=-500, le=9000)


class ContourContribution(Model):
    version: int
    revision: int = Field(default=0, ge=0)
    contours: list[ContourHeight] = Field(min_length=1, max_length=300)
    intervalM: FiniteFloat | None = Field(default=None, gt=0, le=100)
    heightReference: Literal['reference', 'relative'] = 'reference'


class Anchor(Model):
    pixel: Point
    lnglat: Point
    purpose: Literal['fit', 'validation'] = 'fit'


class FieldCheck(Model):
    pixel: Point
    lnglat: Point
    accuracyM: FiniteFloat = Field(gt=0, le=1000)
    measuredAt: FiniteFloat
    receivedAt: FiniteFloat | None = None
    rawTimestamp: FiniteFloat | None = None
    positionClock: Literal['unix-ms', 'unix-seconds', 'received'] | None = None
    sourceHash: str | None = Field(default=None, min_length=1, max_length=128)
    imageSize: tuple[int, int] | None = None

    @model_validator(mode='after')
    def plausible_position(self):
        if not (-180 <= self.lnglat[0] <= 180 and -90 <= self.lnglat[1] <= 90):
            raise ValueError('经纬度无效')
        if (self.sourceHash is None) != (self.imageSize is None):
            raise ValueError('请同时提供核查所用的原图标识和像素尺寸')
        if self.receivedAt is not None and not -250 <= self.receivedAt-self.measuredAt <= 10000:
            raise ValueError('定位时间与接收时间不一致，请重新采集')
        return self


class AnchorRequest(Model):
    version: int
    anchors: list[Anchor] = Field(min_length=3, max_length=200)


class TerrainRequest(Model):
    version: int = Field(ge=1)


class ReviewRequest(Model):
    version: int
    registrationChecked: bool
    controlsChecked: bool
    passagesChecked: bool
    notes: str = Field(default='', max_length=2000)


class ReleaseRequest(Model):
    assetId: str
    planId: str
    title: str = Field(default='深大定向越野课', min_length=1, max_length=100)
    collectHeights: bool = False


class HeightSample(Model):
    t: FiniteFloat
    lng: FiniteFloat
    lat: FiniteFloat
    h: FiniteFloat
    hacc: FiniteFloat = Field(ge=0)
    vacc: FiniteFloat | None = Field(default=None, ge=0)


class HeightSamples(Model):
    deviceId: str = Field(min_length=16, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    samples: list[HeightSample] = Field(max_length=live_elevation.MAX_BATCH)


class LiveElevationAction(Model):
    action: Literal['enable', 'disable', 'clear', 'adopt']


class Credentials(Model):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


class Registration(Credentials):
    claimOriginal: bool = False
    originalToken: str | None = Field(default=None, max_length=200)


class PasswordChange(Model):
    oldPassword: str = Field(min_length=1, max_length=200)
    newPassword: str = Field(min_length=1, max_length=200)


class ClaimRequest(Model):
    originalToken: str | None = Field(default=None, max_length=200)


class GroupCreate(Model):
    name: str = Field(min_length=1, max_length=40)
    title: str | None = Field(default=None, max_length=60)
    releaseId: str | None = Field(default=None, pattern=r'^[0-9a-f]{32}$')
    teamId: str | None = Field(default=None, min_length=1, max_length=50)
    center: Point | None = None


class GroupJoin(Model):
    code: str = Field(min_length=1, max_length=20)
    name: str = Field(min_length=1, max_length=40)
    teamId: str | None = Field(default=None, min_length=1, max_length=50)


class SharedPosition(Model):
    lnglat: Point
    accuracyM: FiniteFloat = Field(ge=0, le=10000)
    headingDeg: FiniteFloat | None = Field(default=None, ge=0, le=360)
    timestampMs: FiniteFloat


class GroupSync(Model):
    sharing: bool = False
    position: SharedPosition | None = None
    after: int = Field(default=0, ge=0, le=10**9, strict=True)


class GroupMessage(Model):
    kind: Literal['text', 'pin', 'help', 'resolved']
    text: str | None = Field(default=None, max_length=200)
    lnglat: Point | None = None
    after: int = Field(default=0, ge=0, le=10**9, strict=True)


class GroupManage(Model):
    action: Literal['lock', 'unlock', 'remove', 'close']
    memberId: str | None = Field(default=None, pattern=r'^[0-9a-f]{8}$')


class PhotoExport(Model):
    format: Literal['pdf', 'long-image', 'images']


class PhotoFinish(Model):
    exportId: str = Field(pattern=r'^[0-9a-f]{32}$')


class SiteRequest(Model):
    name: str = Field(min_length=1, max_length=40)
    bbox: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class ProgressReport(Model):
    teamId: str = Field(min_length=1, max_length=50)
    deviceId: str = Field(pattern=r'^[A-Za-z0-9_-]{8,64}$')
    revision: int = Field(ge=0, le=10**9, strict=True)
    completed: list[str] = Field(default_factory=list, max_length=60)
    checkIns: dict[str, FiniteFloat] = Field(default_factory=dict, max_length=60)
    departed: list[str] = Field(default_factory=list, max_length=60)
    arrived: bool = False
    arrivedAt: FiniteFloat | None = None


class SessionRequest(Model):
    action: Literal['start', 'reset']


class NavigationRequest(Model):
    teamId: str = Field(min_length=1, max_length=50)
    lnglat: Point
    accuracyM: FiniteFloat = Field(ge=0, le=10000)
    timestampMs: FiniteFloat
    completedControlIds: list[str] = Field(default_factory=list, max_length=60)
    surfaceId: str | None = Field(default=None, min_length=1, max_length=50)


class ElevationEdit(Model):
    version: int = Field(ge=0)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    enabled: bool | None = None
    activity: Literal['auto', 'foot', 'walk', 'run', 'bicycle', 'exclude'] | None = None


class ElevationDelete(Model):
    version: int = Field(ge=0)


@app.exception_handler(ValueError)
async def value_error(request, exc):
    return JSONResponse(status_code=422, content={'detail': str(exc)})


@app.exception_handler(accounts.AuthError)
async def auth_error(request, exc):
    return JSONResponse(status_code=400, content={'detail': str(exc)})


@app.exception_handler(groups.Gone)
async def group_gone(request, exc):
    # The phone forgets this membership instead of retrying it.
    return JSONResponse(status_code=410, content={'detail': str(exc)})


@app.exception_handler(photos.PhotoConflict)
async def photo_conflict(request, exc):
    return JSONResponse(status_code=409, content={'detail': str(exc)})


@app.exception_handler(photos.PhotoStorageFull)
async def photo_storage_full(request, exc):
    return JSONResponse(status_code=507, content={'detail': str(exc)})


@app.exception_handler(store.WorkspaceChanged)
async def workspace_changed(request, exc):
    return JSONResponse(status_code=409, content={'detail': str(exc), 'accountChanged': True})


@app.exception_handler(elevation.Conflict)
async def elevation_conflict(request, exc):
    return JSONResponse(status_code=409, content={'detail': str(exc)})


@app.exception_handler(elevation.NotOwner)
async def elevation_not_owner(request, exc):
    return JSONResponse(status_code=403, content={'detail': str(exc)})


WRITES = ('POST', 'PUT', 'PATCH', 'DELETE')
OPEN_PATHS = re.compile(r'/api/(?:health|auth/[a-z-]+|groups(?:/.*)?)')
STUDENT_READS = re.compile(r'/api/releases/[0-9a-f]{32}(?:/(?:status|progress|overlay\.png|sheet-photos/[A-Za-z0-9_-]+\.jpg|route-map|qr\.png|reference|live-elevation(?:/[0-9a-f]{40}\.png)?))?')
STUDENT_WRITES = re.compile(r'/api/releases/[0-9a-f]{32}/(?:navigate|progress|elevation-samples)')
OWNER_PATHS = re.compile(r'/api/releases/[0-9a-f]{32}/(?:session|groups|live-elevation)')


def access_scope(method, path):
    """Who may call: anyone, a compute worker, the course's owner, or the workbench's owner."""
    if path.startswith('/api/cluster/worker/'):
        return 'cluster'
    if path == '/api/cluster/status' and method in ('GET', 'HEAD'):
        return 'open'
    if path == '/api/elevation' or path.startswith('/api/elevation/'):
        return 'open' if method in ('GET', 'HEAD') else 'contributor'
    if not path.startswith(('/api/', '/assets/maps/')) or OPEN_PATHS.fullmatch(path):
        return 'open'
    if (method in ('GET', 'HEAD') and STUDENT_READS.fullmatch(path)) or (method == 'POST' and STUDENT_WRITES.fullmatch(path)):
        return 'open'
    return 'owner' if OWNER_PATHS.fullmatch(path) else 'workbench'


def original_open():
    # Visitors without a session keep using the original workbench, under
    # its teacher token, until an account claims it.
    return accounts.legacy_owner() is None


@app.middleware('http')
async def origin_guard(request: Request, call_next):
    # Guard cross-origin writes. A signed-in account acts only on its own
    # workbench and needs no teacher token there; course reads stay public.
    if request.method in WRITES:
        origin = request.headers.get('origin')
        if origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
            from urllib.parse import urlparse
            if urlparse(origin).netloc != request.headers.get('host'):
                return JSONResponse(status_code=403, content={'detail': '不允许跨站修改课程'})
    scope = access_scope(request.method, request.url.path)
    if scope == 'cluster':
        if not cluster.enabled():
            return JSONResponse(status_code=503, content={'detail': '未启用分布式算力节点（需配置 DIRMAP_WORKER_TOKEN）'})
        if not cluster.verify_token(request.headers.get('authorization', '')):
            return JSONResponse(status_code=401, content={'detail': '算力节点认证失败'})
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Cache-Control'] = 'no-store'
        return response
    if scope != 'open':
        user = current_user(request)
        expected = request.headers.get('x-dirmap-workbench')
        claims = [expected]
        if request.url.path.startswith('/assets/maps/'):
            claims.append(request.query_params.get('workbench'))
        if (any(claim is not None and claim != accounts.workbench_scope(user) for claim in claims)
                or (user and request.method in WRITES and request.headers.get('origin') and expected is None)):
            return JSONResponse(status_code=409, content={'detail': '登录账号或工作台已变化，请刷新页面后再操作', 'accountChanged': True})
    if scope != 'open' and current_user(request) is None:
        if scope == 'contributor':
            return JSONResponse(status_code=401, content={'detail': '请登录后贡献或管理自己的轨迹', 'login': True})
        if not await anyio.to_thread.run_sync(original_open):
            return JSONResponse(status_code=401, content={'detail': '请先登录', 'login': True})
        # Students hold the course link, so its groups' positions and the
        # course list are the teacher's alone, as every change is.
        token = os.environ.get('DIRMAP_ADMIN_TOKEN')
        if token and (request.method in WRITES or request.url.path == '/api/releases' or scope == 'owner'):
            if not secrets.compare_digest(request.headers.get('x-dirmap-token', ''), token):
                return JSONResponse(status_code=401, content={'detail': '请输入教师管理口令'})
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    if scope != 'open' or request.url.path.startswith(('/api/jobs', '/api/groups', '/api/auth')) or request.url.path.endswith(('/progress', '/groups')):
        response.headers['Cache-Control'] = 'no-store'
    return response


class AccountMiddleware:
    """Bind each API request to the signed-in account's workbench."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not scope['path'].startswith(('/api/', '/assets/maps/')):
            return await self.app(scope, receive, send)
        token = Request(scope).cookies.get(accounts.COOKIE)
        user = await anyio.to_thread.run_sync(accounts.session_user, token) if token else None
        scope['dirmap.user'] = user
        guard = None
        if access_scope(scope['method'], scope['path']) not in ('open', 'cluster'):
            guard = (lambda: accounts.workspace_matches(user['id'], user['workspace'])) if user else (lambda: accounts.legacy_owner() is None)
        with store.using(user['workspace'] if user else store.LEGACY), store.guarded(guard):
            await self.app(scope, receive, send)


app.add_middleware(AccountMiddleware)


def current_user(request):
    return request.scope.get('dirmap.user')


def account_view(user):
    owner = accounts.legacy_owner()
    return {'user': {key: value for key, value in user.items() if key != 'workspace'} if user else None,
            'original': {'claimed': owner is not None, 'tokenRequired': bool(os.environ.get('DIRMAP_ADMIN_TOKEN')),
                         'hasData': None if owner else accounts.legacy_has_data()}}


def signed_in(request, token, user):
    response = JSONResponse(account_view(user))
    response.set_cookie(accounts.COOKIE, token, max_age=accounts.SESSION_SEC, httponly=True, samesite='lax',
                        secure=request.url.scheme == 'https', path='/')
    return response


def client_address(request):
    return request.client.host if request.client else 'unknown'


@app.get('/api/auth/me')
def me(request: Request):
    return account_view(current_user(request))


@app.post('/api/auth/register')
def register(body: Registration, request: Request):
    token, user = accounts.register(body.username, body.password, client_address(request),
                                    claim_legacy=body.claimOriginal, legacy_token=body.originalToken)
    return signed_in(request, token, user)


@app.post('/api/auth/login')
def login(body: Credentials, request: Request):
    token, user = accounts.login(body.username, body.password, client_address(request))
    return signed_in(request, token, user)


@app.post('/api/auth/logout')
def logout(request: Request):
    accounts.logout(request.cookies.get(accounts.COOKIE))
    response = JSONResponse(account_view(None))
    response.delete_cookie(accounts.COOKIE, path='/')
    return response


@app.post('/api/auth/password')
def change_password(body: PasswordChange, request: Request):
    user = current_user(request)
    if user is None:
        raise HTTPException(401, '请先登录')
    accounts.change_password(user, body.oldPassword, body.newPassword, request.cookies.get(accounts.COOKIE, ''))
    return account_view(user)


@app.post('/api/auth/claim-original')
def claim_original(body: ClaimRequest, request: Request):
    user = current_user(request)
    if user is None:
        raise HTTPException(401, '请先登录')
    return account_view(accounts.claim_legacy(user, body.originalToken))


@app.get('/api/health')
def health(request: Request, lng: FiniteFloat | None = None, lat: FiniteFloat | None = None):
    from datetime import date
    from pygeomag import GeoMag
    today = date.today()
    decimal_year = today.year + (today-date(today.year, 1, 1)).days / ((date(today.year+1, 1, 1)-date(today.year, 1, 1)).days)
    # The compass corrects magnetic north at the course's own place.
    frame = Frame(lng, lat) if lng is not None and lat is not None and abs(lng) <= 180 and abs(lat) <= 85 else Frame()
    declination = None
    if 2025 <= decimal_year <= 2030:
        declination = GeoMag().calculate(glat=frame.lat, glon=frame.lng, alt=0, time=decimal_year).d
    deployment = store.read_json(store.ROOT/'deployment.json', {})
    nodes = cluster.status(request.app.state.jobs) if hasattr(request.app.state, 'jobs') else None
    return {'status': 'ok', 'version': '0.1.0', 'frame': frame.as_dict(),
            'revision': deployment.get('revision'),
            'adminTokenRequired': bool(os.environ.get('DIRMAP_ADMIN_TOKEN')),
            'magneticDeclinationDeg': declination, 'magneticModel': 'WMM-2025', 'modelDate': today.isoformat(),
            **({'computeNodes': {'enabled': nodes['enabled'], 'online': nodes['online'],
                                 'compatible': nodes['compatible'], 'totalCpus': nodes['totalCpus']}} if nodes else {})}


class WorkerHeartbeat(Model):
    workerId: str = Field(min_length=4, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    cpuCount: int = Field(ge=1, le=512, strict=True)
    ramMiB: int = Field(ge=128, le=4_194_304, strict=True)
    platform: str = Field(min_length=1, max_length=64)
    implementation: str = Field(min_length=8, max_length=80)
    kinds: list[str] = Field(default_factory=lambda: list(cluster.OFFLOADABLE_KINDS), max_length=32)
    busyJobs: int = Field(default=0, ge=0, le=64, strict=True)
    maxJobs: int = Field(default=1, ge=1, le=64, strict=True)


class WorkerClaim(WorkerHeartbeat):
    waitSec: FiniteFloat = Field(default=2.0, ge=0, le=5.0)


class WorkerProgress(Model):
    workerId: str = Field(min_length=4, max_length=64)
    leaseToken: str = Field(min_length=16, max_length=64)
    progress: FiniteFloat = Field(ge=0, le=100)
    message: str = Field(default='', max_length=200)


class WorkerFailure(Model):
    workerId: str = Field(min_length=4, max_length=64)
    leaseToken: str = Field(min_length=16, max_length=64)
    error: str = Field(default='RemoteWorkerError', max_length=120)
    message: str = Field(default='远端计算失败', max_length=500)
    cancelled: bool = False


@app.get('/api/cluster/status')
def cluster_status(request: Request):
    return JSONResponse(cluster.status(request.app.state.jobs), headers={'Cache-Control': 'no-store'})


@app.post('/api/cluster/worker/heartbeat')
def worker_heartbeat(body: WorkerHeartbeat, request: Request):
    request.app.state.jobs.heartbeat(
        body.workerId, body.name, body.cpuCount, body.ramMiB, body.platform,
        body.implementation, body.kinds, body.busyJobs, body.maxJobs)
    return {'ok': True, 'serverImplementation': service.implementation_signature()}


@app.post('/api/cluster/worker/claim')
def worker_claim(body: WorkerClaim, request: Request):
    queue = request.app.state.jobs
    queue.heartbeat(body.workerId, body.name, body.cpuCount, body.ramMiB, body.platform,
                    body.implementation, body.kinds, body.busyJobs, body.maxJobs)
    allowed = [k for k in body.kinds if k in cluster.OFFLOADABLE_KINDS]
    deadline = time.monotonic()+float(body.waitSec)
    while True:
        row = queue.claim_remote(body.workerId, body.name, body.implementation, allowed)
        if row is not None:
            if cluster.reconcile_recovered(queue, row):
                continue
            try:
                manifest = cluster.build_job_manifest(row)
            except Exception as exc:
                queue.remote_finish(row['id'], body.workerId, row['lease_token'],
                                    error=type(exc).__name__, message=str(exc))
                raise ValueError(f'准备远端任务输入失败：{exc}') from exc
            return {'claimed': True, **manifest}
        remaining = deadline-time.monotonic()
        if remaining <= 0 or queue.stop.is_set():
            return {'claimed': False, 'serverImplementation': service.implementation_signature()}
        queue.remote_wake.wait(min(.25, remaining))
        queue.remote_wake.clear()


@app.get('/api/cluster/worker/jobs/{job_id}/file')
def worker_job_file(job_id: str, workerId: str, leaseToken: str, key: str, request: Request):
    target = cluster.resolve_job_file(request.app.state.jobs, job_id, workerId, leaseToken, key)
    if target is None:
        raise HTTPException(404, '未找到任务输入文件或租约已失效')
    return FileResponse(target, headers={'Cache-Control': 'no-store'})


@app.post('/api/cluster/worker/jobs/{job_id}/progress')
def worker_job_progress(job_id: str, body: WorkerProgress, request: Request):
    ack = request.app.state.jobs.remote_progress(job_id, body.workerId, body.leaseToken, body.progress, body.message)
    if ack is None:
        raise HTTPException(409, '任务租约已失效')
    return ack


@app.post('/api/cluster/worker/jobs/{job_id}/complete')
async def worker_job_complete(
    job_id: str, request: Request,
    workerId: str = Form(...), leaseToken: str = Form(...), result: str = Form(...),
    bundle: UploadFile | None = File(None),
):
    import json as _json
    try:
        parsed_result = _json.loads(result)
    except ValueError as exc:
        raise ValueError('回传结果 JSON 格式无效') from exc
    archive_bytes = b''
    if bundle is not None:
        try:
            archive_bytes = await bundle.read(cluster.MAX_BUNDLE_BYTES+1)
            if len(archive_bytes) > cluster.MAX_BUNDLE_BYTES:
                raise ValueError('回传产物超出 128 MiB 限制')
        finally:
            await bundle.close()
    try:
        return await anyio.to_thread.run_sync(
            cluster.commit_remote_result, request.app.state.jobs, job_id, workerId, leaseToken, parsed_result, archive_bytes)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post('/api/cluster/worker/jobs/{job_id}/fail')
def worker_job_fail(job_id: str, body: WorkerFailure, request: Request):
    ok = request.app.state.jobs.remote_finish(
        job_id, body.workerId, body.leaseToken,
        error=None if body.cancelled else body.error,
        message=body.message, cancelled=body.cancelled)
    if not ok:
        raise HTTPException(409, '任务租约已失效')
    cluster.cleanup_manifest(job_id, body.leaseToken)
    return {'ok': True}


def submit_elevation_rebuild(request):
    with store.LOCK:
        if not elevation.public_status()['needsRebuild']:
            return None
        payload = {}
        return request.app.state.jobs.submit('elevation_rebuild', 'shared-elevation', payload,
            service.job_inputs('elevation_rebuild', 'shared-elevation', payload), workspace=store.current_workspace())


@app.get('/api/elevation')
def shared_elevation():
    return JSONResponse(elevation.public_status(), headers={'Cache-Control': 'no-store'})


@app.get('/api/elevation/regions/{region_id}')
def elevation_region(region_id: str, track: str | None = None):
    return JSONResponse(elevation.model_grid(region_id, track), headers={'Cache-Control': 'no-store'})


@app.get('/api/elevation/tracks/{track_id}')
def elevation_track_detail(track_id: str):
    return JSONResponse(elevation.track_detail(track_id), headers={'Cache-Control': 'no-store'})


@app.get('/api/elevation/regions/{region_id}/travel')
def elevation_travel_details(region_id: str, track: str | None = None):
    from . import travel
    return JSONResponse(travel.diagnostics(region_id, track), headers={'Cache-Control': 'no-store'})


@app.get('/api/elevation/artifacts/{name}/relief.png')
def elevation_relief(name: str, style: Literal['relief', 'contours'] = 'relief'):
    # Named by content: an image never changes and is cached for good.
    if not re.fullmatch('[0-9a-f]{40}', name):
        raise HTTPException(404)
    path = elevation.root()/'models'/(name+'.npz')
    if not path.is_file():
        raise HTTPException(404, '这一版共享地形已清理，请刷新')
    built = elevation.models()
    record = next((r for r in [*built['regions'], *built.get('history', [])] if r['artifact'] == f'models/{name}.npz'), None)
    image = elevation_render.relief_png(str(path), path.stat().st_mtime_ns, float(record['spacingM']) if record else 10., style)
    return Response(image, media_type='image/png', headers={'Cache-Control': 'public, max-age=31536000, immutable'})


@app.get('/api/elevation/regions/{region_id}/height.tif')
def elevation_geotiff(region_id: str):
    data = elevation.geotiff(region_id)
    return Response(data, media_type='image/tiff', headers={'Cache-Control': 'no-store',
        'Content-Disposition': f'attachment; filename="DirMap-height-{region_id}.tif"'})


@app.post('/api/elevation/tracks')
async def contribute_elevation(request: Request, files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= 32:
        raise ValueError('每批请选择 1–32 份轨迹')
    sources, total = [], 0
    try:
        for upload in files:
            content = await upload.read(elevation.MAX_FILE_BYTES+1)
            total += len(content)
            if len(content) > elevation.MAX_FILE_BYTES or total > elevation.MAX_BATCH_BYTES:
                raise ValueError('每份轨迹不超过 20 MiB，每批不超过 64 MiB')
            sources.append((upload.filename or 'track.kml', content))
        receipt = await anyio.to_thread.run_sync(elevation.add_tracks, sources, current_user(request))
        job = await anyio.to_thread.run_sync(submit_elevation_rebuild, request)
        return {**receipt, 'job': job}
    finally:
        for upload in files:
            await upload.close()


@app.patch('/api/elevation/tracks/{track_id}')
def edit_elevation_track(track_id: str, body: ElevationEdit, request: Request):
    receipt = elevation.change_track(track_id, current_user(request), body.version, name=body.name, enabled=body.enabled, activity=body.activity)
    return {**receipt, 'job': submit_elevation_rebuild(request)}


@app.delete('/api/elevation/tracks/{track_id}')
def delete_elevation_track(track_id: str, body: ElevationDelete, request: Request):
    receipt = elevation.change_track(track_id, current_user(request), body.version, delete=True)
    return {**receipt, 'job': submit_elevation_rebuild(request)}


@app.post('/api/elevation/rebuild')
def rebuild_elevation(request: Request):
    return {'job': submit_elevation_rebuild(request)}


@app.get('/api/catalog')
def catalog():
    maps = []
    for asset in store.catalog():
        state = store.get_state(asset['id'])
        maps.append({k: v for k, v in asset.items() if k != 'path'} | {'processed': bool(state),
                     'version': state['version'] if state else None,
                     'controls': len(state['controls']) if state else None,
                     'extent': state.get('extent') if state and state.get('registration') else None,
                     'courseDefaults': store.course_defaults(asset['sha256'])})
    legends = [{'name': p.name, 'url': f'/assets/legend/{index}'} for index, p in enumerate(legend_paths())]
    return {'maps': maps, 'legends': legends, 'sites': [sites.public(site) for site in sites.available()],
            'reference': {'crs': 'WGS84', 'name': '深圳大学粤海校区',
            'attribution': '© OpenStreetMap contributors', 'licenseUrl': 'https://www.openstreetmap.org/copyright'}}


def legend_paths():
    return sorted([*store.ROOT.glob('*.pdf'), *store.ROOT.glob('*.png')])


@app.get('/assets/legend/{index}')
def legend(index: int):
    paths = legend_paths()
    if not 0 <= index < len(paths):
        raise HTTPException(404)
    return FileResponse(paths[index])


@app.get('/assets/maps/{asset_id}/original')
def original(asset_id: str):
    return FileResponse(store.get_asset(asset_id)['path'])


@app.get('/assets/maps/{asset_id}/sheet-photos/{photo_id}.jpg')
def sheet_photo(asset_id: str, photo_id: str, v: int | None = None):
    state = store.get_state(asset_id)
    if not state or (v is not None and state['version'] != v):
        raise HTTPException(409, '地图版本已更新，请刷新后查看参考照片')
    photo = next((p for p in state.get('sheetPhotos', []) if p['id'] == photo_id), None)
    if not photo:
        raise HTTPException(404, '参考照片不存在')
    return Response(sheet.archived_photo(store.artifact_path(state, 'sheet-photos.zip'), photo_id),
                    media_type='image/jpeg', headers={'Cache-Control': 'private, no-cache'})


@app.patch('/api/maps/{asset_id}/sheet-photos/{photo_id}')
def label_sheet_photo(asset_id: str, photo_id: str, patch: PhotoLabelPatch):
    with store.LOCK:
        state = store.get_state(asset_id)
        if not state or state['version'] != patch.version:
            raise HTTPException(409, '地图已更新，请刷新后重试')
        photo = next((p for p in state.get('sheetPhotos', []) if p['id'] == photo_id), None)
        if not photo:
            raise HTTPException(404, '参考照片不存在')
        photo.update(label=patch.label.strip() or None, labelSource='manual')
        sheet.link_photos(state['sheetPhotos'], state['controls'])
        state.update(version=state['version']+1, reviewed=False, updatedAt=time.time())
        store.save_state(asset_id, state)
        return state


WEBP_ARTIFACTS = {'overlay.png', 'working.jpg', *store.PLACE_PREVIEWS}


@app.get('/assets/maps/{asset_id}/{artifact}')
def artifact(asset_id: str, artifact: str, v: int | None = None, fmt: Literal['webp'] | None = None):
    if artifact not in ('overlay.png', 'terrain.png', 'terrain-warp.png', 'blocked.png', 'working.jpg', *store.PLACE_PREVIEWS):
        raise HTTPException(404)
    state = store.get_state(asset_id)
    if v is not None and (not state or state['version'] != v):
        raise HTTPException(409, '地图版本已更新，请刷新后查看叠层')
    if artifact in ('overlay.png', 'terrain-warp.png') and state and service.registration_stale(state):
        raise HTTPException(409, '基准图已更新，请重新配准')
    try:
        path = store.artifact_path(state, artifact) if state else store.asset_dir(asset_id)/artifact
    except FileNotFoundError:
        path = None
    if artifact == 'working.jpg' and (path is None or not path.exists()):
        path = Path(store.get_asset(asset_id)['path'])
    if path is None or not path.exists():
        raise HTTPException(404)
    if fmt == 'webp' and artifact in WEBP_ARTIFACTS:
        converted = images.webp_variant(path)
        if converted is not None:
            return FileResponse(converted, media_type='image/webp', headers={'Cache-Control': 'no-cache'})
    return FileResponse(path, headers={'Cache-Control': 'no-cache'})


@app.get('/api/reference')
def reference(site: str = store.DEFAULT_SITE):
    return geojson(sites.reference(site))


@app.get('/api/sites')
def list_sites():
    return [sites.public(site) for site in sites.available()]


@app.post('/api/sites')
def add_site(request: SiteRequest, http_request: Request):
    site = sites.add(request.name, request.bbox)
    return {'site': sites.public(site), 'job': submit_job(http_request, 'site_reference', site['id'], {})}


@app.post('/api/sites/{site_id}/reference')
def refresh_site(site_id: str, http_request: Request):
    if sites.get(site_id).get('builtin'):
        raise ValueError('内置场地的参照随程序发布，无需下载')
    return submit_job(http_request, 'site_reference', site_id, {})


@app.delete('/api/sites/{site_id}')
def remove_site(site_id: str):
    sites.remove(site_id)
    return [sites.public(site) for site in sites.available()]


@app.get('/api/maps/{asset_id}')
def map_state(asset_id: str):
    store.get_asset(asset_id)
    state = store.get_state(asset_id)
    if state is None:
        return {'assetId': asset_id, 'processed': False}
    if service.registration_stale(state):
        state.update(registrationStale=True, reviewed=False)
        for control in state['controls']:
            control.update(calibrated=False, lnglat=None)
        state.setdefault('warnings', []).append('基准图配准已变化，请重新配准当前图幅')
    terrain_stale = state.get('terrainSchema') != service.TERRAIN_SCHEMA
    if terrain_stale:
        state['reviewed'] = False
    return state | {'processed': True, 'terrainStale': terrain_stale}


def submit_job(request: Request, kind, asset_id, payload, expected_version=None):
    request_id = request.headers.get('x-dirmap-request-id')
    if request_id and not re.fullmatch(r'[A-Za-z0-9_-]{8,128}', request_id):
        raise ValueError('提交标识格式不正确')
    queue, workspace = request.app.state.jobs, store.current_workspace()
    prior = queue.by_request(request_id, kind, asset_id, payload, workspace)
    if prior:
        return prior
    with store.LOCK:
        # A matching request may have committed while this server process
        # waited for the map lock; replay it before checking its old version.
        prior = queue.by_request(request_id, kind, asset_id, payload, workspace)
        if prior:
            return prior
        if expected_version is not None:
            state = store.get_state(asset_id)
            if not state or state['version'] != expected_version:
                raise HTTPException(409, '地图已更新，请刷新后重试')
        inputs = service.job_inputs(kind, asset_id, payload)
        return queue.submit(kind, asset_id, payload, inputs, request_id, workspace)


@app.post('/api/maps/{asset_id}/process')
def process_map(asset_id: str, request: Request, preserveRegistration: bool = False):
    payload = {'preserveRegistration': True} if preserveRegistration else {}
    return submit_job(request, 'process', asset_id, payload)


@app.post('/api/maps/{asset_id}/terrain')
def refresh_terrain(asset_id: str, request: TerrainRequest, http_request: Request):
    return submit_job(http_request, 'terrain', asset_id, request.model_dump(), request.version)


@app.get('/api/maps/{asset_id}/layer-candidates')
def layer_candidates(asset_id: str):
    state = store.get_state(asset_id)
    if not state or not state.get('registration'):
        raise ValueError('请先完成地图配准，再核对参照中的桥隧位置')
    return layers.reference_candidates(state, service.reference(asset_id, state))


@app.get('/api/maps/{asset_id}/legend')
def map_legend(asset_id: str):
    """The kinds of ground on this sheet and the coefficients a plan may change."""
    state = store.get_state(asset_id)
    if not state:
        raise ValueError('请先识别地图')
    return service.legend_table(state)


@app.get('/assets/maps/{asset_id}/legend/{class_id}.png')
def map_legend_class(asset_id: str, class_id: str, v: int | None = None):
    state = store.get_state(asset_id)
    if not state:
        raise HTTPException(404)
    if v is not None and state['version'] != v:
        raise HTTPException(409, '地图版本已更新，请刷新后查看叠层')
    return FileResponse(service.legend_overlay(state, class_id), headers={'Cache-Control': 'no-cache'})


@app.get('/api/jobs')
def recent_jobs(request: Request, assetId: str | None = None):
    return request.app.state.jobs.recent(assetId, workspace=store.current_workspace())


@app.get('/api/jobs/request/{request_id}')
def job_by_request(request_id: str, request: Request):
    job = request.app.state.jobs.by_request(request_id, workspace=store.current_workspace())
    if job is None:
        raise HTTPException(404, '未找到这次提交，请检查任务记录后重新操作')
    return job


@app.get('/api/jobs/{job_id}')
def job(job_id: str, request: Request):
    result = request.app.state.jobs.get(job_id, store.current_workspace())
    if result is None:
        raise HTTPException(404, '任务不存在，请检查任务记录和当前地图')
    return result


@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id: str, request: Request):
    result = request.app.state.jobs.cancel(job_id, store.current_workspace())
    if result is None:
        raise HTTPException(404, '任务不存在，请检查任务记录和当前地图')
    return result


@app.post('/api/maps/upload')
async def upload(file: UploadFile = File(...), siteId: str = store.DEFAULT_SITE):
    if Path(file.filename or '').suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp', '.heic', '.heif'):
        raise ValueError('请上传 JPEG、PNG、WebP 或 HEIC 地图')
    sites.get(siteId)
    if sum(not asset.get('builtin') for asset in store.catalog()) >= MAX_UPLOADS:
        raise ValueError(f'每个工作台最多导入 {MAX_UPLOADS} 张地图，请先删除不用的地图')
    if shutil.disk_usage(store.DATA).free < MIN_FREE_BYTES:
        raise ValueError('服务器存储空间不足，暂时不能导入新地图，请联系管理员')
    payload = await file.read(20*1024*1024+1)
    if len(payload) > 20*1024*1024:
        raise ValueError('地图大小不能超过 20 MiB')
    asset_id = 'upload-'+uuid.uuid4().hex[:12]
    path = store.asset_dir(asset_id)/'source.img'
    path.write_bytes(payload)
    try:
        read_image(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    asset = {'id': asset_id, 'path': path.relative_to(store.DATA).as_posix(), 'name': Path(file.filename).stem[:80],
             'filename': Path(file.filename).name, 'role': 'map', 'sha256': hashlib.sha256(payload).hexdigest(),
             'siteId': siteId}
    with store.LOCK:
        uploads = store.read_json(store.uploads_path(), [])
        uploads.append(asset)
        store.atomic_json(store.uploads_path(), uploads)
    return {k: v for k, v in asset.items() if k != 'path'}


@app.delete('/api/maps/{asset_id}')
def delete_map(asset_id: str, request: Request):
    # Published courses keep their own copy of routes and the overlay; they
    # report themselves as replaced once their map is gone.
    with store.LOCK:
        if store.get_asset(asset_id).get('builtin'):
            raise ValueError('内置示例地图不能删除')
        changed = contours.remove_automatic_source(asset_id)
        uploads = store.read_json(store.uploads_path(), [])
        store.atomic_json(store.uploads_path(), [asset for asset in uploads if asset['id'] != asset_id])
        shutil.rmtree(store.asset_dir(asset_id), ignore_errors=True)
        service.forget_graph(asset_id)
    return {'deleted': asset_id, **({'job': submit_elevation_rebuild(request)} if changed else {})}


@app.patch('/api/maps/{asset_id}')
def patch_map(asset_id: str, patch: StatePatch):
    with store.LOCK:
        state = store.get_state(asset_id)
        if not state or state['version'] != patch.version:
            raise HTTPException(409, '地图已更新，请刷新后重试')
        data = patch.model_dump(exclude_none=True)
        for control in data.get('controls', []):
            for p in (control['pixel'], control.get('approachPixel')):
                if p is not None and not (0 <= p[0] < state['width'] and 0 <= p[1] < state['height']):
                    raise ValueError('点位超出地图范围')
        if patch.controls is not None:
            if len({c.id for c in patch.controls}) != len(patch.controls):
                raise ValueError('目标点标识重复')
            previous = {c['id']: c for c in state['controls']}
            for control in data['controls']:
                old = previous.get(control['id'], {})
                fields = set(old.get('manualFields', []))
                fields.update(key for key in ('label', 'pixel', 'approachPixel', 'surfaceId', 'radiusPx', 'role', 'serviceBaseSec', 'servicePerPersonSec')
                              if (key in old or key == 'surfaceId') and control.get(key) != old.get(key))
                if fields:
                    control['manualFields'] = sorted(fields)
                if control['label'] != old.get('label'):
                    control['labelSource'] = 'manual'
                else:
                    for key in ('labelSource', 'labelConfidence', 'labelPixelBox', 'labelAmbiguous', 'confidence'):
                        if key in old:
                            control[key] = old[key]
            present = {c['id'] for c in data['controls']}
            state.setdefault('recognitionExclusions', []).extend(
                {k: old[k] for k in ('id', 'pixel', 'radiusPx') if k in old}
                for identifier, old in previous.items() if identifier not in present)
            state['controls'] = data['controls']
        if patch.edits is not None:
            for edit in data['edits']:
                if any(not (0 <= x < state['width'] and 0 <= y < state['height']) for x, y in edit['pixels']):
                    raise ValueError('通行修正超出地图')
                if edit.get('surfaceId') == 'ground':
                    edit.pop('surfaceId')
                if not edit.get('separateGround'):
                    edit.pop('separateGround', None)
            state['edits'] = data['edits']
        for key in ('surfaces', 'portals'):
            if key in data:
                state[key] = data[key]
        for portal in state.get('portals', []):
            x, y = portal['pixel']
            if not (0 <= x < state['width'] and 0 <= y < state['height']):
                raise ValueError('换层入口超出地图')
        layers.validate(state.get('surfaces', []), state.get('portals', []), state['edits'], state['controls'])
        state.update(version=state['version']+1, reviewed=False, graphHash=None, updatedAt=time.time())
        service.project_controls(state)
        sheet.link_photos(state.get('sheetPhotos', []), state['controls'])
        store.save_state(asset_id, state)
        service.forget_graph(asset_id)
        return state


@app.post('/api/maps/{asset_id}/places/{place_id}')
def adopt_place(asset_id: str, place_id: str, request: TerrainRequest, http_request: Request):
    if not re.fullmatch(r'place-[1-9]', place_id):
        raise ValueError('候选位置标识无效')
    return submit_job(http_request, 'place', asset_id, {'placeId': place_id, 'version': request.version}, request.version)


@app.post('/api/maps/{asset_id}/anchors')
def anchors(asset_id: str, request: AnchorRequest, http_request: Request):
    return submit_job(http_request, 'anchors', asset_id, request.model_dump(), request.version)


@app.get('/api/maps/{asset_id}/field-checks')
def list_field_checks(asset_id: str):
    return field_checks.report(asset_id)


@app.get('/api/maps/{asset_id}/field-checks/export')
def export_field_checks(asset_id: str):
    return JSONResponse(field_checks.export_record(asset_id), headers={
        'Content-Disposition': f'attachment; filename="{asset_id}-gps-checks.json"', 'Cache-Control': 'no-store'})


@app.get('/api/maps/{asset_id}/contours')
def map_contours(asset_id: str):
    state = store.get_state(asset_id)
    if not state:
        raise ValueError('请先识别地图')
    if service.registration_stale(state):
        raise ValueError('基准图已更新，请重新配准后查看等高线')
    return contours.report(state)


@app.post('/api/maps/{asset_id}/contours')
def contribute_map_contours(asset_id: str, body: ContourContribution, request: Request):
    with store.LOCK:
        state = store.get_state(asset_id)
        if not state or state['version'] != body.version:
            raise HTTPException(409, '地图已更新，请重新核对等高线')
        if state.get('contourRevision', 0) != body.revision:
            raise HTTPException(409, '等高线标高已更新，请重新打开核对页')
        if service.registration_stale(state):
            raise ValueError('基准图已更新，请重新配准')
        selected = [item.model_dump() for item in body.contours]
        receipt = contours.contribute(state, selected, current_user(request), body.heightReference)
        state['contourHeights'] = {item['id']: item['heightM'] for item in selected}
        # These annotations change shared terrain, not the map geometry or
        # the frozen heights of an already published class.
        state.update(contourIntervalM=body.intervalM, contourRevision=body.revision+1,
                     contourHeightReference=body.heightReference,
                     contourRegistrationStamp=service.registration_stamp(state), updatedAt=time.time())
        contours.sync_automatic(state, current_user(request))
        store.save_state(asset_id, state)
    return {**receipt, 'state': state, 'job': submit_elevation_rebuild(request)}


@app.post('/api/maps/{asset_id}/contours/automatic')
def automatic_map_contours(asset_id: str, body: ElevationDelete, request: Request):
    with store.LOCK:
        state = store.get_state(asset_id)
        if not state or state['version'] != body.version:
            raise HTTPException(409, '地图已更新，请刷新后重试')
        owner = current_user(request) or {'id': 'original-workbench', 'username': '原工作台'}
        receipt = contours.sync_automatic(state, owner)
        if receipt is None:
            raise ValueError('请先完成地图配准')
        store.save_state(asset_id, state)
    return {**receipt, 'state': state, 'job': submit_elevation_rebuild(request)}


@app.post('/api/maps/{asset_id}/field-checks')
def add_field_check(asset_id: str, check: FieldCheck):
    return field_checks.add(asset_id, check.model_dump())


@app.delete('/api/maps/{asset_id}/field-checks/{check_id}')
def remove_field_check(asset_id: str, check_id: str):
    return field_checks.remove(asset_id, check_id)


@app.post('/api/maps/{asset_id}/review')
def review(asset_id: str, request: ReviewRequest):
    with store.LOCK:
        state = store.get_state(asset_id)
        if not state or request.version != state['version']:
            raise HTTPException(409, '地图已更新，请刷新后重试')
        if not state.get('registration') or not all((request.registrationChecked, request.controlsChecked, request.passagesChecked)):
            raise ValueError('请先完成配准、点位和可通行区域核验')
        if any(c['required'] and (not c.get('calibrated') or c['state'] != 'accepted') for c in state['controls']):
            raise ValueError('仍有必到点未确认或超出配准范围')
        # Students find targets by number; two alike usually mean a misread.
        labels = Counter(c['label'] for c in state['controls'] if c['required'] and c.get('role', 'control') == 'control')
        if repeated := sorted(label for label, count in labels.items() if count > 1):
            raise ValueError(f'必到点编号重复：{"、".join(repeated)}，请先在原图中改正编号')
        state.update(reviewed=True, review={'at': time.time(), **request.model_dump()})
        store.save_state(asset_id, state)
        return state


@app.post('/api/plans')
def plan(request: PlanRequest, http_request: Request):
    # Requests with different constraints are different jobs. Do not dedupe
    # solely by map ID and accidentally return somebody else's route.
    return submit_job(http_request, 'plan', request.assetId, plan_payload(request))


@app.post('/api/plans/auto-teams')
def auto_teams(request: AutoTeamRequest, http_request: Request):
    return submit_job(http_request, 'auto_teams', request.assetId, plan_payload(request))


@app.post('/api/plans/choose-team-count')
def choose_team_count(request: TeamCountChoiceRequest, http_request: Request):
    return submit_job(http_request, 'choose_teams', request.assetId, request.model_dump(exclude_none=True), request.version)


@app.post('/api/plans/refine')
def refine_plan(request: RefinePlanRequest, http_request: Request):
    return submit_job(http_request, 'refine_plan', request.assetId, request.model_dump(), request.version)


@app.post('/api/plans/confirm')
def confirm_plan(request: SavedPlanRequest, http_request: Request):
    return submit_job(http_request, 'confirm_plan', request.assetId, request.model_dump(), request.version)


@app.post('/api/releases')
def release(request: ReleaseRequest):
    if any(c not in '0123456789abcdef' for c in request.planId):
        raise ValueError('路线标识无效')
    with store.LOCK:
        state = store.get_state(request.assetId)
        plan = store.read_json(store.asset_dir(request.assetId)/f'plan-{request.planId}.json')
        if not state or not plan or not state['reviewed']:
            raise ValueError('请先核验地图并生成路线')
        selected = set((plan.get('request') or {}).get('controlIds', []))
        controls = {c['id']: c for c in state['controls']}
        if not plan.get('routes') or not selected or any(identifier not in controls or
                controls[identifier]['state'] != 'accepted' or not controls[identifier].get('calibrated') for identifier in selected):
            raise ValueError('所选路线仍有目标未核验，不能发布')
        if any(a.get('automatic') for a in plan.get('approaches', [])):
            raise ValueError('请先核对并保存建议的到访位置，再生成发布路线')
        if state['version'] != plan['version']:
            raise ValueError('地图或通行状态已变化，请重新生成路线')
        # The course keeps the heights it was planned with; rerouting needs them.
        frozen = plan.get('elevationSnapshot') or service.elevation_routing.snapshot(state, False)
        if not service.elevation_routing.available(frozen):
            raise ValueError('这份路线所用的共享地形快照已清理，请重新生成路线')
        if service.get_graph(state, elevation_snapshot=frozen, measured_only=plan.get('registrationScope') != 'sheet',
                             legend=(plan.get('request') or {}).get('legend')).content_hash != plan['graphHash']:
            raise ValueError('通行算法已更新，请重新生成并核验路线')
        release_id = uuid.uuid4().hex
        site = sites.get(store.site_of(store.get_asset(request.assetId)))
        result = {'id': release_id, 'title': request.title, 'assetId': request.assetId, 'createdAt': time.time(),
                  'siteId': site['id'], 'siteName': site['name'], 'workspace': store.current_workspace(),
                  'plan': plan, 'controls': state['controls'], 'sheetPhotos': state.get('sheetPhotos', []), 'frame': state['frame'], 'extent': state['extent'],
                  'quality': state['quality'], 'review': state['review'], 'version': state['version'],
                  'routingSchema': ROUTING_SCHEMA}
        # Freeze derived raster together with the course. A later source edit
        # never mutates a previously issued student link.
        path = store.DATA/'releases'/release_id
        path.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(store.artifact_path(state, 'overlay.png'), path/'overlay.png')
        if result['sheetPhotos']:
            shutil.copyfile(store.artifact_path(state, 'sheet-photos.zip'), path/'sheet-photos.zip')
        try:
            store.atomic_json(path/'reference.json', geojson(sites.reference(site['id'])))
        except ValueError:
            pass  # a place drawn only by teacher anchors has no OSM reference
        store.atomic_json(path/'release.json', result)
        # Listing a workbench's courses reads this instead of every package.
        store.atomic_json(path/'meta.json', {key: result[key] for key in ('id', 'workspace', 'assetId', 'title', 'createdAt', 'siteId')})
        if request.collectHeights:
            live_elevation.set_enabled(release_id, True)
        return {'id': release_id, 'url': '/?course='+release_id}


def release_owner(path):
    meta = store.read_json(path.parent/'meta.json') or store.read_json(path) or {}
    return meta.get('workspace', store.LEGACY), meta.get('assetId')


@app.get('/api/releases')
def list_releases(request: Request, assetId: str | None = None, limit: int = 20):
    # Course links are the students' access; only their workbench lists them.
    paths = sorted((path for path in (store.DATA/'releases').glob('*/release.json') if re.fullmatch(r'[0-9a-f]{32}', path.parent.name)),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    result = []
    for path in paths:
        if len(result) >= min(50, max(1, limit)):
            break
        workspace, asset = release_owner(path)
        if workspace != store.current_workspace() or (assetId and asset != assetId):
            continue
        release = load_release(path.parent.name)
        teams = progress.summary(release)['teams']
        result.append({'id': release['id'], 'title': release['title'], 'assetId': release['assetId'],
                       'createdAt': release['createdAt'], 'superseded': release['superseded'], 'url': '/?course='+release['id'],
                       'startedAt': progress.started_at(release['id']),
                       'teams': len(teams), 'startedTeams': sum(bool(team['completed']) for team in teams),
                       'finishedTeams': sum(team['finished'] for team in teams),
                       'lastReportAt': max((team['reportedAt'] for team in teams if team['reportedAt']), default=None),
                       'liveElevation': live_elevation.summary(release['id'])})
    return result


def load_release(release_id):
    """A published course, judged against its own workbench's current map."""
    if len(release_id) != 32 or any(c not in '0123456789abcdef' for c in release_id):
        raise HTTPException(404)
    value = store.read_json(store.DATA/'releases'/release_id/'release.json')
    if not value:
        raise HTTPException(404, '课程不存在')
    value.setdefault('workspace', store.LEGACY)
    with store.using(value['workspace']):
        state = store.get_state(value['assetId']) if store.valid_project(value['assetId']) else None
        value['superseded'] = (not state or state['version'] != value['version']
                               or state.get('baseGraphHash', state.get('graphHash')) != value['plan'].get('baseGraphHash', value['plan']['graphHash'])
                               or ((value['plan'].get('elevationSnapshot') or {}).get('gradeSchema', service.elevation_routing.GRADE_SCHEMA) != service.elevation_routing.GRADE_SCHEMA)
                               or state.get('terrainSchema') != service.TERRAIN_SCHEMA
                               or value.get('routingSchema') != ROUTING_SCHEMA
                               or service.registration_stale(state))
    return value


def owned_release(release_id):
    release = load_release(release_id)
    if release['workspace'] != store.current_workspace():
        raise HTTPException(403, '只有发布这门课程的账户可以操作')
    return release


@app.get('/api/releases/{release_id}')
def get_release(release_id: str):
    return {key: value for key, value in load_release(release_id).items() if key != 'workspace'}


@app.get('/api/releases/{release_id}/status')
def release_status(release_id: str):
    # Phones poll this; the full course is downloaded once when opened.
    release = load_release(release_id)
    return {'id': release['id'], 'superseded': release['superseded'], 'routingSchema': release.get('routingSchema'),
            'startedAt': progress.started_at(release_id), 'serverTime': time.time(),
            'liveElevation': live_elevation.enabled(release_id)}


@app.post('/api/releases/{release_id}/session')
def release_session(release_id: str, request: SessionRequest):
    # Staggered departures count from this moment on every phone.
    release = owned_release(release_id)
    if request.action == 'start' and release['superseded']:
        raise HTTPException(409, '课程已更新，不能为旧课程开始计时')
    progress.set_started(release_id, time.time() if request.action == 'start' else None)
    return release_status(release_id)


@app.get('/api/releases/{release_id}/qr.png')
def course_qr(release_id: str, origin: str):
    # Behind a proxy only the teacher's page knows the public address.
    if not re.fullmatch(r'https?://[A-Za-z0-9.-]+(:[0-9]{1,5})?', origin):
        raise ValueError('课程地址无效')
    load_release(release_id)
    return Response(printing.course_qr(f'{origin}/?course={release_id}'), media_type='image/png',
                    headers={'Cache-Control': 'public, max-age=86400'})


@app.get('/api/releases/{release_id}/route-map')
def route_map(release_id: str, team: str):
    release = load_release(release_id)
    image = printing.route_map(release, team, store.DATA/'releases'/release_id/'overlay.png')
    return Response(image, media_type='image/jpeg', headers={'Cache-Control': 'public, max-age=3600'})


@app.get('/api/releases/{release_id}/progress')
def class_progress(release_id: str):
    return progress.summary(load_release(release_id))


@app.post('/api/releases/{release_id}/progress')
def report_progress(release_id: str, report: ProgressReport):
    release = load_release(release_id)
    if release['superseded']:
        raise HTTPException(409, '课程已更新，请使用教师提供的新链接')
    return progress.record(release, report.model_dump())


@app.post('/api/releases/{release_id}/elevation-samples')
def contribute_course_heights(release_id: str, body: HeightSamples):
    release = load_release(release_id)
    if release['superseded']:
        raise HTTPException(409, '课程已更新，请使用教师提供的新链接')
    return live_elevation.record(release, body.deviceId, [sample.model_dump() for sample in body.samples])


@app.get('/api/releases/{release_id}/live-elevation')
def course_live_terrain(release_id: str):
    return JSONResponse(live_elevation.current(load_release(release_id)), headers={'Cache-Control': 'no-store'})


@app.get('/api/releases/{release_id}/live-elevation/{name}.png')
def course_live_relief(release_id: str, name: str, style: Literal['relief', 'contours'] = 'relief'):
    load_release(release_id)
    path = live_elevation.artifact_path(release_id, name)
    if not path.is_file():
        raise HTTPException(404, '临时地形已更新，请刷新')
    return Response(elevation_render.relief_png(str(path), path.stat().st_mtime_ns, style=style), media_type='image/png',
                    headers={'Cache-Control': 'public, max-age=31536000, immutable'})


@app.post('/api/releases/{release_id}/live-elevation')
def manage_course_live_terrain(release_id: str, body: LiveElevationAction, request: Request):
    release = owned_release(release_id)
    if body.action == 'adopt':
        receipt = live_elevation.adopt(release, current_user(request))
        return {**live_elevation.summary(release_id), 'adopted': receipt, 'job': submit_elevation_rebuild(request)}
    if body.action == 'clear':
        live_elevation.clear(release_id)
    else:
        live_elevation.set_enabled(release_id, body.action == 'enable')
    return live_elevation.summary(release_id)


@app.post('/api/releases/{release_id}/navigate')
def navigate(release_id: str, request: NavigationRequest):
    release = load_release(release_id)
    if release['superseded']:
        raise HTTPException(409, '课程已更新，请使用教师提供的新课程链接')
    with store.using(release['workspace']):
        return service.navigate_course(release, request.model_dump())


@app.get('/api/releases/{release_id}/groups')
def release_groups(release_id: str):
    # Where the members of this course's groups are, for its own teacher.
    owned_release(release_id)
    return groups.for_release(release_id)


def group_member(request, group_id):
    if not re.fullmatch(r'[0-9a-f]{16}', group_id):
        raise HTTPException(404)
    return request.headers.get('x-dirmap-member', '')


@app.post('/api/groups')
def create_group(body: GroupCreate, request: Request):
    release = load_release(body.releaseId) if body.releaseId else None
    if release and release['superseded']:
        raise HTTPException(409, '课程已更新，请使用教师提供的新链接')
    return groups.create(body.name, client_address(request), body.title, release, body.teamId, body.center)


@app.post('/api/groups/join')
def join_group(body: GroupJoin, request: Request):
    return groups.join(body.code, body.name, client_address(request), body.teamId)


@app.post('/api/groups/{group_id}/sync')
def sync_group(group_id: str, body: GroupSync, request: Request):
    token = group_member(request, group_id)
    return groups.sync(group_id, token, body.sharing, body.position.model_dump() if body.position else None, body.after)


@app.post('/api/groups/{group_id}/messages')
def group_message(group_id: str, body: GroupMessage, request: Request):
    token = group_member(request, group_id)
    return groups.post(group_id, token, body.kind, body.text, body.lnglat, body.after)


@app.post('/api/groups/{group_id}/leave')
def leave_group(group_id: str, request: Request):
    groups.leave(group_id, group_member(request, group_id))
    return {'left': True}


@app.post('/api/groups/{group_id}/manage')
def manage_group(group_id: str, body: GroupManage, request: Request):
    return groups.manage(group_id, group_member(request, group_id), body.action, body.memberId)


@app.get('/api/groups/{group_id}/photos')
def group_photos(group_id: str, request: Request):
    return photos.album(group_id, group_member(request, group_id))


@app.put('/api/groups/{group_id}/photos/{control_id}')
def upload_group_photo(group_id: str, control_id: str, request: Request, file: Annotated[UploadFile, File()]):
    return photos.put(group_id, group_member(request, group_id), control_id,
                      request.headers.get('x-dirmap-photo-revision', ''), file.file,
                      request.headers.get('x-dirmap-photo-upload', ''))


@app.get('/api/groups/{group_id}/photos/{control_id}/image')
def group_photo_image(group_id: str, control_id: str, revision: str, request: Request, thumbnail: bool = False):
    image = photos.picture(group_id, group_member(request, group_id), control_id, revision, thumbnail)
    return Response(image, media_type='image/jpeg', headers={'Content-Encoding': 'identity'})


@app.delete('/api/groups/{group_id}/photos/{control_id}')
def delete_group_photo(group_id: str, control_id: str, request: Request):
    return photos.delete(group_id, group_member(request, group_id), control_id, request.headers.get('x-dirmap-photo-revision', ''))


@app.post('/api/groups/{group_id}/photos/export')
def export_group_photos(group_id: str, body: PhotoExport, request: Request):
    result = photos.export(group_id, group_member(request, group_id), body.format)
    return Response(result['content'], media_type=result['mediaType'], headers={
        'Content-Disposition': f'attachment; filename="{result["filename"]}"', 'Content-Encoding': 'identity',
        'X-DirMap-Photo-Export': result['exportId'], 'X-DirMap-Photo-Count': str(result['count']),
    })


@app.post('/api/groups/{group_id}/photos/finish')
def finish_group_photos(group_id: str, body: PhotoFinish, request: Request):
    return photos.finish(group_id, group_member(request, group_id), body.exportId)


@app.get('/api/releases/{release_id}/reference')
def release_reference(release_id: str):
    # The place's reference as published, so a course works offline and
    # without access to the teacher's workbench.
    load_release(release_id)
    path = store.DATA/'releases'/release_id/'reference.json'
    if not path.exists():
        return geojson(sites.reference(store.DEFAULT_SITE))
    return JSONResponse(store.read_json(path), headers={'Cache-Control': 'public, max-age=86400'})


@app.get('/api/releases/{release_id}/overlay.png')
def release_overlay(release_id: str, fmt: Literal['webp'] | None = None):
    load_release(release_id)
    path = store.DATA/'releases'/release_id/'overlay.png'
    if fmt == 'webp':
        converted = images.webp_variant(path)
        if converted is not None:
            return FileResponse(converted, media_type='image/webp', headers={'Cache-Control': 'public, max-age=31536000, immutable'})
    return FileResponse(path, headers={'Cache-Control': 'public, max-age=31536000, immutable'})


@app.get('/api/releases/{release_id}/sheet-photos/{photo_id}.jpg')
def released_sheet_photo(release_id: str, photo_id: str):
    release = load_release(release_id)
    if not any(p['id'] == photo_id for p in release.get('sheetPhotos', [])):
        raise HTTPException(404, '参考照片不存在')
    return Response(sheet.archived_photo(store.DATA/'releases'/release_id/'sheet-photos.zip', photo_id),
                    media_type='image/jpeg', headers={'Cache-Control': 'public, max-age=31536000, immutable'})


@app.get('/api/maps/{asset_id}/export')
def export(asset_id: str):
    state = store.get_state(asset_id)
    if not state:
        raise HTTPException(404)
    return JSONResponse(state, headers={'Content-Disposition': f'attachment; filename="{asset_id}.json"'})


DIST = store.ROOT/'web'/'dist'
if DIST.exists():
    @app.get('/')
    @app.get('/index.html')
    def index_page():
        return FileResponse(DIST/'index.html', headers={'Cache-Control': 'no-cache'})

    @app.get('/sw.js')
    def service_worker():
        return FileResponse(DIST/'sw.js', media_type='application/javascript', headers={'Cache-Control': 'no-cache'})

    @app.get('/elevation')
    @app.get('/elevation/')
    def elevation_page():
        return FileResponse(DIST/'elevation.html', headers={'Cache-Control': 'no-cache'})

    app.mount('/', StaticFiles(directory=DIST, html=True), name='web')
else:
    @app.get('/')
    def not_built():
        return JSONResponse({'message': '运行 npm run build 后重启服务，或通过 npm run dev 打开开发界面。'})
