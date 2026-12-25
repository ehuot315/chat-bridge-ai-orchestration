"""Registered workflow templates; workflows may use arbitrary *approved* handlers.

Adding a domain is done by registering a new deterministic workflow template and
its task functions, not by evaluating user-supplied executable code. The shared
store, leases, retry policy, input snapshots and audit history are reused.
"""

import hashlib
import io
import math
import re
from datetime import date

from analytics import read_prices
from market_research import make_observations, research_bytes


MARKET_STAGES = ("validate_market_input", "run_market_forecast", "check_forecast_report", "assemble_market_report")
TEXT_STAGES = ("validate_document", "check_document_structure", "assemble_document_report")


def template_stages(config):
    kind=config.get("workflow_type","portfolio")
    if kind=="market_forecast":
        return MARKET_STAGES
    if kind=="document_quality":
        return TEXT_STAGES
    if kind=="portfolio":
        return None  # Existing portfolio handler owns its optional model stages.
    raise ValueError(f"Unknown workflow template: {kind}")


def market_panel(data):
    return read_prices(io.StringIO(data.decode("utf-8-sig"),newline=""),["QQQ","SPY"])


def check_market_report(data,config,report):
    """Validate sample sizes, fold dates and score bounds, not model efficacy."""
    dates,prices=market_panel(data)
    start_date=date.fromisoformat(config["test_start"])
    checks={"input_hash":report["source_sha256"]==hashlib.sha256(data).hexdigest(),
            "price_observations":report["price_observations"]==len(dates),
            "date_range":report["first_price_date"]==dates[0].isoformat() and report["last_price_date"]==dates[-1].isoformat(),
            "data_kind":report["data_kind"]==config["data_kind"]}
    for target,other in (("QQQ","SPY"),("SPY","QQQ")):
        rows=make_observations(dates,prices[target],prices[other])
        start=next(i for i,row in enumerate(rows) if i>=config["min_train"] and row.signal_date>=start_date)
        test_rows=rows[start:]
        result=report["results"][target]
        prefix=target+"."
        checks[prefix+"test_count"]=result["logistic_model"]["observations"]==len(test_rows)==result["historical_positive_rate_baseline"]["observations"]
        checks[prefix+"first_and_last_dates"]=result["first_out_of_sample_signal_date"]==test_rows[0].signal_date.isoformat() and result["last_outcome_date"]==test_rows[-1].outcome_date.isoformat()
        expected_folds=[{"first_signal_date":rows[i].signal_date.isoformat(),"training_observations":i,
                         "latest_training_outcome":rows[i-1].outcome_date.isoformat()} for i in range(start,len(rows),config["refit_every"])]
        checks[prefix+"folds"]=result["refits"]==expected_folds
        checks[prefix+"no_future_training_outcomes"]=all(f["latest_training_outcome"]<=f["first_signal_date"] for f in result["refits"])
        positive=sum(r.label for r in test_rows)/len(test_rows)
        checks[prefix+"always_up_baseline"]=math.isclose(result["always_up_accuracy"],positive,abs_tol=1e-12)
        for model in ("logistic_model","historical_positive_rate_baseline","constant_half_probability_baseline"):
            metrics=result[model]
            checks[prefix+model+".score_bounds"]=all(isinstance(metrics[k],(float,int)) and math.isfinite(metrics[k]) and 0<=metrics[k]<=1 for k in ("accuracy","brier_score","actual_positive_fraction")) and math.isfinite(metrics["log_loss"]) and metrics["log_loss"]>=0 and (metrics["balanced_accuracy"] is None or 0<=metrics["balanced_accuracy"]<=1)
    return {"passed":sum(checks.values()),"total":len(checks),"all_passed":all(checks.values()),"checks":checks}


def execute_template_stage(task,data,config,digest,outputs):
    if task=="validate_market_input":
        dates,_=market_panel(data)
        return {"input_sha256":digest,"price_observations":len(dates),"first_date":dates[0].isoformat(),"last_date":dates[-1].isoformat(),"data_kind":config["data_kind"]}
    if task=="run_market_forecast":
        return research_bytes(data,date.fromisoformat(config["test_start"]),config["min_train"],config["refit_every"],config["epochs"],config["data_kind"])
    if task=="check_forecast_report":
        result=check_market_report(data,config,outputs["run_market_forecast"])
        if not result["all_passed"]:
            raise ValueError("Forecast methodology checks failed")
        return result
    if task=="assemble_market_report":
        result=outputs["run_market_forecast"]
        comparisons={}
        for symbol,metrics in result["results"].items():
            comparisons[symbol]={"accuracy_difference_vs_always_up":metrics["logistic_model"]["accuracy"]-metrics["always_up_accuracy"],
                                 "brier_difference_vs_historical_rate":metrics["logistic_model"]["brier_score"]-metrics["historical_positive_rate_baseline"]["brier_score"]}
        return {"purpose":"Historical research, not live prediction or trade execution", "input":outputs["validate_market_input"],
                "forecast":result,"methodology_validation":outputs["check_forecast_report"],"benchmark_comparison":comparisons}
    if task=="validate_document":
        text=data.decode("utf-8-sig")
        if not text.strip():
            raise ValueError("Document must not be empty")
        return {"input_sha256":digest,"characters":len(text),"words":len(re.findall(r"\S+",text)),"lines":len(text.splitlines())}
    if task=="check_document_structure":
        headings=[line.strip().lstrip("#").strip().casefold() for line in data.decode("utf-8-sig").splitlines() if line.strip().startswith("#")]
        required=config.get("required_headings",[])
        if not isinstance(required,list) or not required or any(not isinstance(h,str) or not h.strip() for h in required):
            raise ValueError("Provide nonempty required headings")
        missing=[h for h in required if h.strip().casefold() not in headings]
        return {"heading_count":len(headings),"required_headings":required,"missing_headings":missing,"all_present":not missing}
    if task=="assemble_document_report":
        return {"purpose":"Document completeness quality check","input":outputs["validate_document"],"structure":outputs["check_document_structure"]}
    raise ValueError(f"Unknown template task: {task}")
