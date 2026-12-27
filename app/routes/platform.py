import hmac
import logging
import string
from typing import Annotated, Any
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator
from redis.exceptions import RedisError

from app.config import get_settings
from app.platform.evals import run_eval
from app.platform.store import DuplicateTeamNameError, PlatformStore, Team

router = APIRouter(tags=["platform"])
logger = logging.getLogger("ai_gateway.platform")
_TEAM_BEARER_AUTH = HTTPBearer(auto_error=False)

_ADMIN_HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Tomato AI Platform</title>
<style>
body{font:15px system-ui;margin:2rem auto;max-width:1000px;padding:0 1rem;color:#202124}
input,select,button{padding:.5rem;margin:.2rem}table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ddd;padding:.5rem;text-align:left}pre{white-space:pre-wrap}
.row{display:flex;flex-wrap:wrap;align-items:center}
</style>
<h1>Tomato AI Platform</h1>
<div class="row"><label>Admin token <input id="token" type="password" autocomplete="off"></label>
<button id="load">Load dashboard</button></div>
<pre id="metrics"></pre><h2>Teams</h2><table><thead><tr>
<th>Name</th><th>RPM</th><th>Budget ₹</th><th>Spend ₹</th><th>Routing policy</th><th>Actions</th>
</tr></thead><tbody id="teams"></tbody></table>
<h2>Create team</h2><div class="row">
<input id="name" placeholder="Team name"><input id="rpm" type="number" value="60">
<input id="budget" type="number" value="1000">
<select id="policy"><option>cheapest</option><option>fastest</option><option>best_quality</option></select>
<button id="create">Create</button></div><pre id="result"></pre>
<h2>Recent traces</h2><pre id="traces"></pre>
<h2>Shadow comparisons</h2><pre id="shadow"></pre>
<h2>A/B comparison (last 24 hours)</h2><pre id="ab"></pre>
<script>
const token=()=>document.getElementById("token").value;
const call=async(path,options={})=>{const r=await fetch(path,{...options,headers:{
"Content-Type":"application/json","X-Tomato-Admin-Token":token(),...(options.headers||{})}});
const body=await r.json();if(!r.ok)throw Error(body.detail||r.statusText);return body;};
const text=(id,value)=>document.getElementById(id).textContent=value;
async function load(){try{
const [d,t,tr,sh,ab]=await Promise.all([call("/api/admin/dashboard"),call("/api/admin/teams"),
call("/api/admin/traces"),call("/api/admin/shadow-reports"),call("/api/admin/ab-reports")]);
text("metrics",JSON.stringify(d,null,2));text("traces",JSON.stringify(tr.traces,null,2));
text("shadow",JSON.stringify(sh.reports,null,2));
text("ab",JSON.stringify(ab,null,2));
const body=document.getElementById("teams");body.replaceChildren();
for(const team of t.teams){const row=document.createElement("tr");
const nameCell=document.createElement("td");nameCell.textContent=team.name;row.append(nameCell);
const rpmCell=document.createElement("td"),rpmInput=document.createElement("input");
rpmInput.type="number";rpmInput.value=team.rpm;rpmCell.append(rpmInput);row.append(rpmCell);
const budgetCell=document.createElement("td"),budgetInput=document.createElement("input");
budgetInput.type="number";budgetInput.step="0.01";budgetInput.value=team.budget_inr;
budgetCell.append(budgetInput);row.append(budgetCell);
const spendCell=document.createElement("td");spendCell.textContent=team.budget_used_inr.toFixed(4);
row.append(spendCell);
const policyCell=document.createElement("td"),select=document.createElement("select");
for(const option of ["cheapest","fastest","best_quality"]){const item=document.createElement("option");
item.value=option;item.textContent=option;select.append(item);}select.value=team.route_policy;
select.onchange=async()=>{try{await call("/api/admin/teams/"+team.id,{method:"PATCH",
body:JSON.stringify({route_policy:select.value})});}catch(e){text("result",e.message);}};
policyCell.append(select);row.append(policyCell);
const actionsCell=document.createElement("td"),saveButton=document.createElement("button");
saveButton.textContent="Save";saveButton.onclick=async()=>{try{await call("/api/admin/teams/"+team.id,
{method:"PATCH",body:JSON.stringify({rpm:Number(rpmInput.value),budget_inr:Number(budgetInput.value),
route_policy:select.value})});text("result","Team updated.");}catch(e){text("result",e.message);}};
actionsCell.append(saveButton);
const rotateButton=document.createElement("button");
rotateButton.textContent="Rotate key";rotateButton.onclick=async()=>{try{const result=await call(
"/api/admin/teams/"+team.id+"/keys",{method:"POST"});text("result","New key (copy now): "+result.api_key);
}catch(e){text("result",e.message);}};actionsCell.append(rotateButton);row.append(actionsCell);body.append(row);}
}catch(e){text("metrics",e.message);}}
document.getElementById("load").onclick=load;
document.getElementById("create").onclick=async()=>{try{const result=await call("/api/admin/teams",{
method:"POST",body:JSON.stringify({name:document.getElementById("name").value,
rpm:Number(document.getElementById("rpm").value),budget_inr:Number(document.getElementById("budget").value),
route_policy:document.getElementById("policy").value})});text("result","API key (copy now): "+result.api_key);
await load();}catch(e){text("result",e.message);}};
</script></html>"""


class EvalTeamRequest(BaseModel):
    name: str = "eval-team"
    rpm: int = Field(default=60, gt=0)
    budget_inr: float = Field(default=1000.0, gt=0)
    blocked_topics: list[str] = Field(default_factory=list)


class PromptRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    template: str = Field(min_length=1, max_length=20000)
    team_id: str | None = None

    @field_validator("template")
    @classmethod
    def validate_template(cls, value: str) -> str:
        if not string.Template(value).is_valid():
            raise ValueError("Prompt contains an invalid template placeholder")
        return value


class PromptPromotionRequest(BaseModel):
    version: int = Field(gt=0)
    team_id: str | None = None


class PromptRenderRequest(BaseModel):
    variables: dict[str, str] = Field(default_factory=dict)


class EvalDatasetRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    cases: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class EvalRunRequest(BaseModel):
    dataset_id: str
    prompt_name: str
    versions: list[int] = Field(min_length=2, max_length=10)
    models: list[str] = Field(min_length=2, max_length=10)


class RoutePolicyRequest(BaseModel):
    route_policy: str


class AdminTeamCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    rpm: int = Field(default=60, gt=0)
    budget_inr: float = Field(default=1000.0, gt=0)
    blocked_topics: list[str] = Field(default_factory=list)
    route_policy: str = "cheapest"


class AdminTeamUpdateRequest(BaseModel):
    rpm: int | None = Field(default=None, gt=0)
    budget_inr: float | None = Field(default=None, gt=0)
    blocked_topics: list[str] | None = None
    route_policy: str | None = None

def get_platform_store(request: Request) -> PlatformStore:
    store = getattr(request.app.state, "platform_store", None)
    if store is None:
        raise RuntimeError("Platform store was not initialized")
    return store


def get_authenticated_team(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_TEAM_BEARER_AUTH)
    ],
) -> Team:
    worker_token = request.headers.get("X-Tomato-Internal-Token")
    worker_team_id = request.headers.get("X-Tomato-Team-ID")
    if worker_token is not None or worker_team_id is not None:
        expected = get_settings().admin_token
        if (
            request.url.path != "/v1/chat/completions"
            or not expected
            or not worker_token
            or not worker_team_id
            or not hmac.compare_digest(worker_token, expected)
        ):
            raise HTTPException(status_code=401, detail="Invalid internal worker credentials")
        team = get_platform_store(request).get_team_by_id(worker_team_id)
        if team is None:
            raise HTTPException(status_code=401, detail="Invalid internal worker team")
        return team
    if credentials is None:
        raise HTTPException(status_code=401, detail="A bearer API key is required")
    api_key = credentials.credentials.strip()
    if not api_key:
        raise HTTPException(status_code=401, detail="A bearer API key is required")
    team = get_platform_store(request).get_team_by_key(api_key)
    if team is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return team


def require_admin(
    x_tomato_admin_token: Annotated[str | None, Header()] = None,
) -> None:
    expected = get_settings().admin_token
    if not expected:
        raise HTTPException(status_code=503, detail="Admin API is not configured")
    if not x_tomato_admin_token or not hmac.compare_digest(x_tomato_admin_token, expected):
        raise HTTPException(status_code=401, detail="Invalid admin token")


@router.post("/api/eval/team")
async def create_eval_team(
    request: Request,
    payload: EvalTeamRequest | None = None,
) -> dict[str, str]:
    if not get_settings().enable_eval_hooks:
        raise HTTPException(status_code=404, detail="Eval hooks are disabled")
    values = payload or EvalTeamRequest()
    _, api_key = get_platform_store(request).create_team(
        name=values.name,
        rpm=values.rpm,
        budget_inr=values.budget_inr,
        blocked_topics=values.blocked_topics,
        name_collision="number",
    )
    return {"api_key": api_key}


@router.get("/api/eval/providers")
async def list_eval_providers() -> dict[str, list[str]]:
    if not get_settings().enable_eval_hooks:
        raise HTTPException(status_code=404, detail="Eval hooks are disabled")
    settings = get_settings()
    providers = []
    if settings.gemini_api_key:
        providers.append("gemini")
    if settings.groq_api_key:
        providers.append("groq")
    if settings.openrouter_api_key:
        providers.append("openrouter")
    if settings.openai_api_key:
        providers.append("openai")
    return {"providers": providers}


@router.get("/api/admin/dashboard", dependencies=[Depends(require_admin)])
async def admin_dashboard(request: Request) -> dict:
    return get_platform_store(request).dashboard()


@router.get("/admin", response_class=HTMLResponse)
async def admin_ui() -> HTMLResponse:
    return HTMLResponse(_ADMIN_HTML)


@router.get("/api/admin/teams", dependencies=[Depends(require_admin)])
async def admin_teams(request: Request) -> dict:
    return {"teams": get_platform_store(request).list_teams()}


@router.post("/api/admin/teams", dependencies=[Depends(require_admin)])
async def admin_create_team(
    payload: AdminTeamCreateRequest,
    request: Request,
) -> dict[str, str]:
    try:
        team, api_key = get_platform_store(request).create_team(
            name=payload.name,
            rpm=payload.rpm,
            budget_inr=payload.budget_inr,
            blocked_topics=payload.blocked_topics,
            route_policy=payload.route_policy,
            name_collision="reject",
        )
    except DuplicateTeamNameError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"team_id": team.id, "name": team.name, "api_key": api_key}


@router.patch(
    "/api/admin/teams/{team_id}",
    dependencies=[Depends(require_admin)],
)
async def admin_update_team(
    team_id: str,
    payload: AdminTeamUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    try:
        updated = get_platform_store(request).update_team_settings(
            team_id,
            rpm=payload.rpm,
            budget_inr=payload.budget_inr,
            blocked_topics=payload.blocked_topics,
            route_policy=payload.route_policy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Team not found")
    return {"team_id": team_id, "updated": True}


@router.post(
    "/api/admin/teams/{team_id}/keys",
    dependencies=[Depends(require_admin)],
)
async def rotate_team_key(
    team_id: str,
    request: Request,
) -> dict[str, str]:
    api_key = get_platform_store(request).rotate_api_key(team_id)
    if api_key is None:
        raise HTTPException(status_code=404, detail="Team not found")
    return {"team_id": team_id, "api_key": api_key}


@router.get("/api/admin/traces", dependencies=[Depends(require_admin)])
async def admin_traces(
    request: Request,
    limit: int = 100,
) -> dict:
    if not 1 <= limit <= 1000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000")
    return {"traces": get_platform_store(request).list_traces(limit=limit)}


@router.get("/api/admin/shadow-reports", dependencies=[Depends(require_admin)])
async def admin_shadow_reports(
    request: Request,
    limit: int = 100,
) -> dict:
    if not 1 <= limit <= 1000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000")
    return {"reports": get_platform_store(request).list_shadow_reports(limit=limit)}


@router.get("/api/admin/ab-reports", dependencies=[Depends(require_admin)])
async def admin_ab_reports(request: Request) -> dict[str, Any]:
    settings = get_settings()
    candidate_model = settings.ab_test_candidate_model
    return {
        "candidate_model": candidate_model,
        "candidate_percentage": settings.ab_test_candidate_percentage,
        "report": (
            get_platform_store(request).ab_test_report(candidate_model)
            if candidate_model
            else None
        ),
    }


@router.put(
    "/api/admin/teams/{team_id}/policy",
    dependencies=[Depends(require_admin)],
)
async def update_team_policy(
    team_id: str,
    payload: RoutePolicyRequest,
    request: Request,
) -> dict[str, str]:
    try:
        updated = get_platform_store(request).update_route_policy(
            team_id, payload.route_policy
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Team not found")
    return {"team_id": team_id, "route_policy": payload.route_policy}


@router.post("/api/admin/prompts", dependencies=[Depends(require_admin)])
async def create_prompt_version(
    payload: PromptRequest,
    request: Request,
) -> dict:
    store = get_platform_store(request)
    if payload.team_id and store.get_team_by_id(payload.team_id) is None:
        raise HTTPException(status_code=404, detail="Team not found")
    return store.create_prompt(payload.name, payload.template, payload.team_id)


@router.post(
    "/api/admin/prompts/{name}/promote",
    dependencies=[Depends(require_admin)],
)
async def promote_prompt_version(
    name: str,
    payload: PromptPromotionRequest,
    request: Request,
) -> dict[str, Any]:
    store = get_platform_store(request)
    if payload.team_id and store.get_team_by_id(payload.team_id) is None:
        raise HTTPException(status_code=404, detail="Team not found")
    if not store.promote_prompt(name, payload.version, payload.team_id):
        raise HTTPException(status_code=404, detail="Prompt version not found")
    return {"name": name, "version": payload.version, "active": True}


@router.get("/api/prompts/{name}")
async def get_active_prompt(
    name: str,
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
) -> dict:
    prompt = get_platform_store(request).get_prompt(name, team.id)
    if prompt is None:
        raise HTTPException(status_code=404, detail="Prompt not found")
    return prompt


@router.post("/api/prompts/{name}/render")
async def render_active_prompt(
    name: str,
    payload: PromptRenderRequest,
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
) -> dict[str, Any]:
    prompt = get_platform_store(request).get_prompt(name, team.id)
    if prompt is None:
        raise HTTPException(status_code=404, detail="Prompt not found")
    try:
        rendered = string.Template(prompt["template"]).substitute(payload.variables)
    except KeyError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Missing prompt variable: {exc.args[0]}",
        ) from exc
    return {"name": name, "version": prompt["version"], "prompt": rendered}


@router.post("/api/evals/datasets")
async def create_eval_dataset(
    payload: EvalDatasetRequest,
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
) -> dict[str, str]:
    dataset_id = get_platform_store(request).create_eval_dataset(
        team.id,
        payload.name,
        payload.cases,
    )
    return {"dataset_id": dataset_id}


@router.post("/api/evals/runs", status_code=202)
async def create_eval_run(
    payload: EvalRunRequest,
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
) -> dict[str, str]:
    store = get_platform_store(request)
    queue = getattr(request.app.state, "job_queue", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="Evaluation queue is unavailable")
    worker_token = get_settings().admin_token
    if not worker_token:
        raise HTTPException(
            status_code=503,
            detail="Evaluation worker authentication is not configured",
        )
    if store.get_eval_dataset(team.id, payload.dataset_id) is None:
        raise HTTPException(status_code=404, detail="Evaluation dataset not found")
    for version in payload.versions:
        if store.get_prompt(payload.prompt_name, team.id, version) is None:
            raise HTTPException(
                status_code=404,
                detail=f"Prompt version {version} not found",
            )
    run_id = store.create_eval_run(
        team.id,
        payload.dataset_id,
        payload.prompt_name,
        payload.versions,
        payload.models,
    )
    try:
        await queue.enqueue_eval(
            {
                "team_id": team.id,
                "run_id": run_id,
                "dataset_id": payload.dataset_id,
                "prompt_name": payload.prompt_name,
                "versions": payload.versions,
                "models": payload.models,
            }
        )
    except RedisError as exc:
        store.update_eval_run(run_id, "failed", {"error": "queue_unavailable"})
        logger.exception("eval_enqueue_failed run_id=%s", run_id)
        raise HTTPException(status_code=503, detail="Evaluation queue is unavailable") from exc
    return {"run_id": run_id, "status": "queued"}


@router.get("/api/evals/runs/{run_id}")
async def get_eval_run(
    run_id: str,
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
) -> dict:
    run = get_platform_store(request).get_eval_run(team.id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    return run


@router.get("/api/team/traces")
async def team_traces(
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
    limit: int = 100,
) -> dict:
    if not 1 <= limit <= 1000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000")
    return {
        "traces": get_platform_store(request).list_traces(team_id=team.id, limit=limit)
    }
