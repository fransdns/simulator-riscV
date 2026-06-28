"""
FastAPI backend for the RISC-V 32-bit ISA Simulator
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from pathlib import Path
import uvicorn

from simulator import RISCVSimulator

app = FastAPI(title="RISC-V Simulator")

# One global simulator instance per server process (single-user tool)
sim = RISCVSimulator()

# Serve static files (our UI)
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# -----------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


# -----------------------------------------------------------------------
# API endpoints
# -----------------------------------------------------------------------
@app.post("/api/load")
async def load_program(file: UploadFile = File(...)):
    """Upload a raw RISC-V 32-bit binary and load it into the simulator."""
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    sim.load(data)
    return {"ok": True, "bytes_loaded": len(data), "state": sim.get_state()}


@app.post("/api/step")
def step():
    """Execute one instruction and return updated state."""
    result = sim.step()
    state  = sim.get_state()
    return {"step_result": result, "state": state}


@app.get("/api/state")
def get_state():
    """Return the current CPU state (PC, registers)."""
    return sim.get_state()


@app.post("/api/reset")
def reset():
    """Reset CPU registers and PC but keep memory intact."""
    sim.reset()
    return {"ok": True, "state": sim.get_state()}


class MemoryQuery(BaseModel):
    start: int = 0
    length: int = 64


@app.post("/api/memory")
def get_memory(query: MemoryQuery):
    """Return a slice of memory."""
    rows = sim.get_memory_range(query.start, query.length)
    return {"rows": rows, "start": query.start, "length": query.length}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
