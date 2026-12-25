"""Portable versioned checkpoints and non-destructive local restoration.

An envelope contains only the completed prefix of a registered workflow plus its
input and configuration. Digests detect accidental corruption, not malicious
tampering or sender authenticity. Never import checkpoints from untrusted sources.
Restricted market data may be forked locally but may not be exported.
"""

import base64
import binascii
import json
import time

from workflow import encode,sha256,stage_names


ENVELOPE_VERSION=1
MAX_PORTABLE_INPUT_BYTES=5_000_000


def snapshot(store,workflow_id,revision=None):
    with store.connect() as db:
        workflow=db.execute("SELECT * FROM workflows WHERE id=?",(workflow_id,)).fetchone()
        if workflow is None:
            raise KeyError(workflow_id)
        requested=workflow["revision"] if revision is None else revision
        if type(requested) is not int or not 0<=requested<=workflow["revision"]:
            raise ValueError("Invalid or unavailable committed revision")
        config=json.loads(workflow["config"])
        stages=stage_names(config)
        tasks=db.execute("SELECT name,status,output FROM tasks WHERE workflow_id=? ORDER BY position",(workflow_id,)).fetchall()
        if tuple(row["name"] for row in tasks)!=tuple(stages):
            raise ValueError("Stored stage definition does not match registered template")
        completed=[]
        for row in tasks[:requested]:
            if row["status"]!="done" or row["output"] is None:
                raise ValueError("Incomplete committed prefix")
            completed.append({"stage":row["name"],"output_json":row["output"],
                              "sha256":sha256(row["output"].encode())})
        return {"schema":"chat-bridge-checkpoint","version":ENVELOPE_VERSION,"source_workflow_id":workflow_id,
                "revision":requested,"config":config,"input_base64":base64.b64encode(workflow["input_csv"]).decode("ascii"),
                "input_sha256":workflow["input_sha256"],"completed":completed}


def export_checkpoint(store,workflow_id,revision=None,*,confirm_shareable=False):
    if not confirm_shareable:
        raise ValueError("Explicit confirmation that input and outputs are shareable is required")
    envelope=snapshot(store,workflow_id,revision)
    # Our actual market provider dataset is licensed for private use only.
    if envelope["config"].get("data_kind")=="authorized-market-data":
        raise ValueError("Private market data cannot be exported; use a local fork or synthetic reproduction")
    validate(envelope,portable=True)
    return envelope


def validate(envelope,*,portable):
    expected={"schema","version","source_workflow_id","revision","config","input_base64","input_sha256","completed"}
    if not isinstance(envelope,dict) or set(envelope)!=expected or envelope["schema"]!="chat-bridge-checkpoint" or envelope["version"]!=ENVELOPE_VERSION:
        raise ValueError("Unsupported checkpoint schema or fields")
    config=envelope["config"]
    if not isinstance(config,dict) or not isinstance(envelope["source_workflow_id"],str) or not envelope["source_workflow_id"].strip():
        raise ValueError("Invalid source id or configuration")
    if portable and config.get("data_kind")=="authorized-market-data":
        raise ValueError("Import of private market data through portable checkpoint is not allowed")
    stages=stage_names(config)
    revision=envelope["revision"]
    completed=envelope["completed"]
    if type(revision) is not int or not isinstance(completed,list) or len(completed)!=revision or not 0<=revision<=len(stages):
        raise ValueError("Revision does not match completed prefix")
    if not isinstance(envelope["input_base64"],str):
        raise ValueError("Input must be encoded text")
    if portable and len(envelope["input_base64"])>4*((MAX_PORTABLE_INPUT_BYTES+2)//3):
        raise ValueError("Portable checkpoint input exceeds size limit")
    try:
        data=base64.b64decode(envelope["input_base64"],validate=True)
    except (ValueError,binascii.Error) as error:
        raise ValueError("Invalid encoded input") from error
    if portable and len(data)>MAX_PORTABLE_INPUT_BYTES:
        raise ValueError("Portable checkpoint input exceeds size limit")
    if sha256(data)!=envelope["input_sha256"]:
        raise ValueError("Input digest mismatch")
    for index,item in enumerate(completed):
        if not isinstance(item,dict) or set(item)!={"stage","output_json","sha256"} or item["stage"]!=stages[index] or not isinstance(item["output_json"],str):
            raise ValueError("Completed task sequence does not match registered template")
        raw=item["output_json"]
        if sha256(raw.encode())!=item["sha256"] or encode(json.loads(raw))!=raw:
            raise ValueError("Completed output digest or canonical representation mismatch")
    return data,config,stages,revision,completed


def _restore(store,new_id,envelope,*,portable):
    if not isinstance(new_id,str) or not new_id.strip():
        raise ValueError("New workflow id must not be empty")
    data,config,stages,revision,completed=validate(envelope,portable=portable)
    with store.connect(write=True) as db:
        if db.execute("SELECT 1 FROM workflows WHERE id=?",(new_id,)).fetchone():
            raise ValueError("Destination workflow already exists; refusing to overwrite")
        db.execute("INSERT INTO workflows(id,config,input_csv,input_sha256,created_at,revision) VALUES(?,?,?,?,?,?)",
                   (new_id,encode(config),data,envelope["input_sha256"],time.time(),revision))
        for i,stage in enumerate(stages):
            if i<revision:
                db.execute("INSERT INTO tasks(workflow_id,position,name,status,attempts,output) VALUES(?,?,?,'done',0,?)",
                           (new_id,i,stage,completed[i]["output_json"]))
            else:
                db.execute("INSERT INTO tasks(workflow_id,position,name) VALUES(?,?,?)",(new_id,i,stage))
        store._event(db,new_id,"restored_checkpoint",detail={"source_workflow_id":envelope["source_workflow_id"],
                     "source_revision":revision,"portable_import":portable,"input_sha256":envelope["input_sha256"]})
        for i,item in enumerate(completed):
            store._event(db,new_id,"restored_task",item["stage"],{"revision":i+1,"output_sha256":item["sha256"]})
    return {"workflow_id":new_id,"restored_from":envelope["source_workflow_id"],"restored_revision":revision,
            "pending_tasks":len(stages)-revision,"portable":portable}


def import_checkpoint(store,new_id,envelope):
    return _restore(store,new_id,envelope,portable=True)


def fork_workflow(store,source_id,new_id,revision):
    return _restore(store,new_id,snapshot(store,source_id,revision),portable=False)
