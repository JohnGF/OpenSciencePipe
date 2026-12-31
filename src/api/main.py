from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import os
import logging
import pandas as pd
from src.orchestrators.pipeline_manager import PipelineManager
from src.core.collection import (
    UnifiedCollector,
    PEER_REVIEWED_SOURCES,
    PREPRINT_SOURCES,
    PATENT_SOURCES,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Bibliometric Research API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared state
pipeline = PipelineManager(output_dir="outputs/pipeline_results")
collector = UnifiedCollector()
active_tasks = {}

# Static files for results and data
os.makedirs("outputs/pipeline_results", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
app.mount("/api/results", StaticFiles(directory="outputs/pipeline_results"), name="results")
app.mount("/api/outputs", StaticFiles(directory="outputs"), name="outputs")
os.makedirs("data", exist_ok=True)
app.mount("/api/data", StaticFiles(directory="data"), name="data")

# --- API ROUTES ---

@app.get("/api/health")
def health_check():
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except:
        gpu_available = os.environ.get("NVIDIA_VISIBLE_DEVICES") != "void"
    return {"status": "healthy", "gpu_available": gpu_available}

class CollectionRequest(BaseModel):
    query: str
    limit: int = 100
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    sources: Optional[List[str]] = None
    include_preprints: bool = False
    include_patents: bool = False

@app.get("/api/sources")
def list_sources():
    """Return available collection sources, their category, and key configuration status."""
    sources = []
    for name in collector.collectors.keys():
        if name in PATENT_SOURCES:
            category = "patent"
        elif name in PREPRINT_SOURCES:
            category = "preprint"
        elif name in PEER_REVIEWED_SOURCES:
            category = "peer_reviewed"
        else:
            category = "other"
        sources.append({
            "name": name,
            "category": category,
            "has_key": collector.has_key_for(name),
        })
    return {"sources": sources}

@app.post("/api/collect")
async def collect_papers(request: CollectionRequest, background_tasks: BackgroundTasks):
    task_id = f"collect_{request.query.replace(' ', '_')}"
    def run_collection():
        try:
            active_tasks[task_id] = "running"
            df = collector.fetch_all(
                request.query,
                limit_per_source=request.limit,
                start_year=request.start_year,
                end_year=request.end_year,
                sources=request.sources,
                include_preprints=request.include_preprints,
                include_patents=request.include_patents,
            )
            if df.empty:
                active_tasks[task_id] = "failed: no data found"
                return
            safe_query = request.query.replace(' ', '_').replace('/', '_')
            filename = f"data/collected_{safe_query}.csv"
            df.to_csv(filename, index=False)
            active_tasks[task_id] = f"completed: {filename}"
        except Exception as e:
            active_tasks[task_id] = f"error: {str(e)}"
    background_tasks.add_task(run_collection)
    return {"task_id": task_id, "status": "accepted"}

@app.get("/api/tasks/{task_id}")
async def get_task_status(task_id: str):
    return {"task_id": task_id, "status": active_tasks.get(task_id, "not_found")}

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

@app.get("/api/list-folders")
def list_folders():
    """Lists directories in the workspace containing CSV, Parquet, or output files."""
    folders = []
    
    # Check direct workspace folders
    for item in os.listdir(WORKSPACE_ROOT):
        full_p = os.path.join(WORKSPACE_ROOT, item)
        if os.path.isdir(full_p) and not item.startswith(".") and item not in ["frontend", "src", "node_modules", ".venv", "__pycache__", "outputs"]:
            try:
                files = os.listdir(full_p)
                if any(f.endswith((".csv", ".parquet")) for f in files):
                    folders.append(item)
            except Exception:
                pass

    # Check runs inside outputs/ (preferring outputs/<run>/data when CSV/Parquet files live there)
    outputs_dir = os.path.join(WORKSPACE_ROOT, "outputs")
    if os.path.isdir(outputs_dir):
        for item in os.listdir(outputs_dir):
            full_p = os.path.join(outputs_dir, item)
            if not os.path.isdir(full_p):
                continue
            data_sub = os.path.join(full_p, "data")
            if os.path.isdir(data_sub):
                try:
                    if any(f.endswith((".csv", ".parquet")) for f in os.listdir(data_sub)):
                        folders.append(os.path.join("outputs", item, "data"))
                except Exception:
                    pass
            try:
                if any(f.endswith((".csv", ".parquet")) for f in os.listdir(full_p)):
                    folders.append(os.path.join("outputs", item))
            except Exception:
                pass

    return {"folders": sorted(folders)}

@app.get("/api/list-data")
def list_data():
    files = [f for f in os.listdir("data") if os.path.isfile(os.path.join("data", f))] if os.path.exists("data") else []
    return {"data": files}

@app.get("/api/list-results")
def list_results():
    res_dir = "outputs/pipeline_results" if os.path.exists("outputs/pipeline_results") else "pipeline_results"
    files = [f for f in os.listdir(res_dir) if os.path.isfile(os.path.join(res_dir, f))] if os.path.exists(res_dir) else []
    return {"results": files}

@app.get("/api/list-files/{folder_path:path}")
def list_files_in_folder(folder_path: str):
    target_dir = os.path.abspath(os.path.join(WORKSPACE_ROOT, folder_path))
    if not target_dir.startswith(WORKSPACE_ROOT) or not os.path.exists(target_dir):
        raise HTTPException(status_code=404, detail="Folder not found")
    
    files = [f for f in os.listdir(target_dir) if os.path.isfile(os.path.join(target_dir, f))]
    data_sub = os.path.join(target_dir, "data")
    if os.path.isdir(data_sub):
        for f in os.listdir(data_sub):
            if os.path.isfile(os.path.join(data_sub, f)):
                files.append(os.path.join("data", f))
    return {"folder": folder_path, "files": sorted(files)}

@app.get("/api/dataset-preview-path")
def preview_dataset_path(path: str):
    file_path = os.path.abspath(os.path.join(WORKSPACE_ROOT, path))
    if not file_path.startswith(WORKSPACE_ROOT) or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    try:
        filename = os.path.basename(file_path)
        if filename.endswith(".csv"):
            df = pd.read_csv(file_path, nrows=2000)
        elif filename.endswith(".parquet"):
            df = pd.read_parquet(file_path)
            df = df.head(2000)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
            
        df = df.fillna("")
        columns = df.columns.tolist()
        rows = df.to_dict(orient="records")
        return {"columns": columns, "rows": rows, "total_rows": len(df), "filename": filename, "path": path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse dataset: {str(e)}")

@app.get("/api/dataset-preview/{folder}/{filename}")
def preview_dataset(folder: str, filename: str):
    rel_path = os.path.join(folder, filename)
    return preview_dataset_path(rel_path)

@app.get("/api/file/{file_path:path}")
def get_workspace_file(file_path: str):
    abs_path = os.path.abspath(os.path.join(WORKSPACE_ROOT, file_path))
    if not abs_path.startswith(WORKSPACE_ROOT) or not os.path.isfile(abs_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(abs_path)


def _safe_int(val, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val, default: float = 0.0) -> float:
    import math
    if val is None or pd.isna(val):
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_str(val, default: str = "") -> str:
    if val is None or pd.isna(val):
        return default
    return str(val)


def _is_within_workspace(target_path: str) -> bool:
    return os.path.commonpath([WORKSPACE_ROOT, target_path]) == WORKSPACE_ROOT


def _resolve_network_files(folder_path: str) -> dict:
    """Locate network CSV files in a folder or its data/ subdirectory."""
    target_dir = os.path.abspath(os.path.join(WORKSPACE_ROOT, folder_path))
    if not _is_within_workspace(target_dir) or not os.path.isdir(target_dir):
        raise HTTPException(status_code=404, detail="Folder not found")

    search_dirs = [target_dir]
    data_sub = os.path.join(target_dir, "data")
    if os.path.isdir(data_sub):
        search_dirs.append(data_sub)

    found = {}
    for d in search_dirs:
        for key, fname in [
            ("nodes", "network_nodes.csv"),
            ("edges", "network_edges.csv"),
            ("cocitations", "network_cocitations.csv"),
        ]:
            p = os.path.join(d, fname)
            if key not in found and os.path.isfile(p):
                found[key] = p
    return found


@app.get("/api/network-folders")
def list_network_folders():
    """List output folders containing co-authorship or co-citation network CSVs."""
    outputs_dir = os.path.join(WORKSPACE_ROOT, "outputs")
    folders = []
    if os.path.isdir(outputs_dir):
        for item in sorted(os.listdir(outputs_dir)):
            rel = os.path.join("outputs", item)
            full_p = os.path.join(WORKSPACE_ROOT, rel)
            if not os.path.isdir(full_p):
                continue
            found = _resolve_network_files(rel)
            if ("nodes" in found and "edges" in found) or "cocitations" in found:
                types = []
                if "nodes" in found and "edges" in found:
                    types.append("coauthorship")
                if "cocitations" in found:
                    types.append("cocitation")
                folders.append({"folder": rel, "types": types})
    return {"folders": folders}


@app.get("/api/network-graph")
def get_network_graph(folder: str, graph_type: str = "coauthorship", max_edges: int = 250):
    """Return a bounded JSON subgraph (nodes + edges) for interactive browser rendering."""
    import networkx as nx

    max_edges = max(20, min(int(max_edges), 1000))
    found = _resolve_network_files(folder)
    available_types = []
    if "nodes" in found and "edges" in found:
        available_types.append("coauthorship")
    if "cocitations" in found:
        available_types.append("cocitation")

    if not available_types:
        raise HTTPException(status_code=404, detail=f"No network CSVs found in {folder}")

    if graph_type not in available_types:
        graph_type = available_types[0]

    if graph_type == "coauthorship":
        edges_df = pd.read_csv(found["edges"])
        total_edges = len(edges_df)
        w_col = "weight" if "weight" in edges_df.columns else "Weight"
        if w_col in edges_df.columns:
            edges_df[w_col] = pd.to_numeric(edges_df[w_col], errors="coerce").fillna(1.0)
            edges_df = edges_df.nlargest(max_edges, w_col)
        else:
            edges_df = edges_df.head(max_edges)

        nodes_df = pd.read_csv(found["nodes"])
        keep_ids = set(edges_df["source_id"].tolist() + edges_df["dest_id"].tolist()) if "source_id" in edges_df.columns else set()
        if keep_ids and "vertex" in nodes_df.columns:
            nodes_df = nodes_df[nodes_df["vertex"].isin(keep_ids)]
        else:
            nodes_df = nodes_df.head(max_edges)

        nodes = [
            {
                "id": _safe_int(r.get("vertex")),
                "name": _safe_str(r.get("author_name"), _safe_str(r.get("vertex"))),
                "citations": _safe_int(r.get("total_citations")),
                "publications": _safe_int(r.get("num_publications"), 1),
                "pagerank": _safe_float(r.get("pagerank")),
                "community": _safe_int(r.get("partition")),
                "affiliations": _safe_str(r.get("affiliations_str")),
            }
            for _, r in nodes_df.iterrows()
        ]
        edges = [
            {
                "sourceId": _safe_int(r.get("source_id")),
                "destId": _safe_int(r.get("dest_id")),
                "sourceName": _safe_str(r.get("source"), _safe_str(r.get("source_id"))),
                "destName": _safe_str(r.get("destination"), _safe_str(r.get("dest_id"))),
                "weight": _safe_float(r.get(w_col), 1.0),
            }
            for _, r in edges_df.iterrows()
        ]
        return {
            "folder": folder,
            "graph_type": "coauthorship",
            "available_types": available_types,
            "total_edges": total_edges,
            "nodes": nodes,
            "edges": edges,
        }

    # Co-citation graph (bounded sample of first 100k rows for interactive responsiveness)
    cc_df = pd.read_csv(found["cocitations"], nrows=100000)
    total_edges = len(cc_df)
    w_col = "co_citation_count" if "co_citation_count" in cc_df.columns else "weight"
    if w_col in cc_df.columns:
        cc_df[w_col] = pd.to_numeric(cc_df[w_col], errors="coerce").fillna(1.0)
        cc_df = cc_df.nlargest(max_edges, w_col)
    else:
        cc_df = cc_df.head(max_edges)

    G = nx.Graph()
    meta: dict = {}
    for _, r in cc_df.iterrows():
        c1 = _safe_str(r.get("cited_1")).strip()
        c2 = _safe_str(r.get("cited_2")).strip()
        w = _safe_float(r.get(w_col), 1.0)
        if not c1 or not c2:
            continue
        G.add_edge(c1, c2, weight=w)
        if c1 not in meta:
            a1 = _safe_str(r.get("authors_1")).split(";")[0].strip()
            y1 = _safe_str(r.get("year_1"))
            short1 = c1.rstrip("/").split("/")[-1]
            meta[c1] = {
                "label": f"{a1} ({y1}) [{short1}]" if a1 else short1,
                "affiliations": f"{_safe_str(r.get('authors_1'))} ({y1})".strip(),
            }
        if c2 not in meta:
            a2 = _safe_str(r.get("authors_2")).split(";")[0].strip()
            y2 = _safe_str(r.get("year_2"))
            short2 = c2.rstrip("/").split("/")[-1]
            meta[c2] = {
                "label": f"{a2} ({y2}) [{short2}]" if a2 else short2,
                "affiliations": f"{_safe_str(r.get('authors_2'))} ({y2})".strip(),
            }

    try:
        comms = nx.community.louvain_communities(G, weight="weight", seed=42)
        part = {n: cid for cid, c in enumerate(comms) for n in c}
    except Exception:
        part = {n: 0 for n in G.nodes()}

    try:
        pr = nx.pagerank(G, weight="weight")
    except Exception:
        pr = {n: 0.0 for n in G.nodes()}

    node_ids = {n: idx for idx, n in enumerate(G.nodes())}
    nodes = [
        {
            "id": node_ids[n],
            "name": meta[n]["label"],
            "citations": int(round(G.degree(n, weight="weight"))),
            "publications": int(G.degree(n)),
            "pagerank": float(pr.get(n, 0.0)),
            "community": int(part.get(n, 0)),
            "affiliations": meta[n]["affiliations"],
        }
        for n in G.nodes()
    ]
    edges = [
        {
            "sourceId": node_ids[u],
            "destId": node_ids[v],
            "sourceName": meta[u]["label"],
            "destName": meta[v]["label"],
            "weight": float(d.get("weight", 1.0)),
        }
        for u, v, d in G.edges(data=True)
    ]
    return {
        "folder": folder,
        "graph_type": "cocitation",
        "available_types": available_types,
        "total_edges": total_edges,
        "nodes": nodes,
        "edges": edges,
    }

# --- FRONTEND SERVING ---

frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "out"))

# Mount static Next.js assets for both root and /biblio routes
if os.path.exists(os.path.join(frontend_path, "_next")):
    next_dir = os.path.join(frontend_path, "_next")
    app.mount("/_next", StaticFiles(directory=next_dir), name="next-static")
    app.mount("/biblio/_next", StaticFiles(directory=next_dir), name="next-static-biblio")

# Catch-all for the frontend
@app.get("/{rest_of_path:path}")
async def serve_frontend(rest_of_path: str):
    # Skip API calls
    if rest_of_path.startswith("api/"):
        raise HTTPException(status_code=404)
        
    # Normalize path by stripping optional 'biblio/' prefix
    clean_path = rest_of_path
    if clean_path.startswith("biblio/"):
        clean_path = clean_path[len("biblio/"):]
    elif clean_path == "biblio":
        clean_path = ""

    # Check direct file existence
    file_path = os.path.join(frontend_path, clean_path)
    if os.path.isfile(file_path):
        return FileResponse(file_path)

    file_path_orig = os.path.join(frontend_path, rest_of_path)
    if os.path.isfile(file_path_orig):
        return FileResponse(file_path_orig)

    # Return 404 for missing static assets instead of falling back to index.html
    ext = os.path.splitext(clean_path)[1].lower()
    if ext in [".js", ".css", ".map", ".json", ".ico", ".png", ".jpg", ".jpeg", ".svg", ".woff", ".woff2", ".ttf"] or clean_path.startswith("_next/"):
        raise HTTPException(status_code=404, detail="File not found")

    # Serve index.html for Next.js client-side routing
    index_file = os.path.join(frontend_path, "index.html")
    if os.path.isfile(index_file):
        return FileResponse(index_file)

    raise HTTPException(status_code=404, detail="Frontend build not found")


