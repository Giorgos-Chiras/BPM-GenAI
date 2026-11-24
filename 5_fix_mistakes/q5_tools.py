"""The only Python functions that the Question 5 LLMs may call."""

from q5_results import (get_correction_comparison, get_correction_validation,
                        prepare_result_file)

from analysis_tools import (get_average_duration, get_case_details,
                            get_correction_explanation, get_error_summary,
                            get_evaluation_metrics, get_method_info,
                            get_original_case_details, run_correction)


def make_tool(name, description, properties=None, required=None):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        },
    }


APPROACH = {"type": "string", "enum": ["statistical", "ml"]}
CASE = {"type": "string", "description": "Case identifier, e.g. Case_5"}
ACTIVITY = {"type": "string", "description": "Activity name from the event log"}
ISSUE = {"type": "string", "enum": ["overall", "missing", "truncated", "out_of_order"]}
FILE_ID = {"type": "string", "enum": ["statistical_csv", "ml_csv", "statistical_xes", "ml_xes", "evaluation_summary_csv", "evaluation_details_csv", "evaluation_summary_json"]}

TOOLS = [
    make_tool("get_error_summary", "Count the different kinds of detected timestamp errors."),
    make_tool("get_original_case_details",
              "Read the original CSV events, recorded timestamps, users and costs for a case without applying a correction method. Use for requests about original or logged values.",
              {"case_id": CASE}, ["case_id"]),
    make_tool("run_correction", "Execute the actual timestamp correction method, optionally for one case.",
              {"approach": APPROACH, "case_id": CASE}, ["approach"]),
    make_tool("get_case_details", "Show every event and timestamp in one case after applying the chosen approach.",
              {"approach": APPROACH, "case_id": CASE}, ["approach", "case_id"]),
    make_tool("get_correction_explanation", "Retrieve the actual numeric calculation used to correct a case.",
              {"approach": APPROACH, "case_id": CASE}, ["approach", "case_id"]),
    make_tool("get_average_duration", "Calculate the mean elapsed time since the previous event, optionally for one activity.",
              {"approach": APPROACH, "activity": ACTIVITY}, ["approach"]),
    make_tool("get_method_info", "Describe the implemented algorithm and its limitations.",
              {"approach": APPROACH}, ["approach"]),
    make_tool("get_evaluation_metrics", "Get measured MAE, MSE, RMSE and detection metrics from the controlled test.",
              {"approach": APPROACH, "issue_type": ISSUE}, ["approach"]),
    make_tool("get_correction_validation", "Validate data preservation, timestamp formats, and chronological order after correction. This does not establish true event times.",
              {"approach": APPROACH}, ["approach"]),
    make_tool("get_correction_comparison", "Compare original, Statistical, and Random Forest timestamps, optionally for one CaseID. For all cases returns only flagged events.",
              {"case_id": CASE}),
    make_tool("prepare_result_file", "Prepare a downloadable result file. For an XES export choose statistical_xes or ml_xes; use the exact file_id. The interface will display a download link.",
              {"file_id": FILE_ID}, ["file_id"]),
]

FUNCTIONS = {
    "get_error_summary": get_error_summary,
    "get_original_case_details": get_original_case_details,
    "run_correction": run_correction,
    "get_case_details": get_case_details,
    "get_correction_explanation": get_correction_explanation,
    "get_average_duration": get_average_duration,
    "get_method_info": get_method_info,
    "get_evaluation_metrics": get_evaluation_metrics,
    "get_correction_validation": get_correction_validation,
    "get_correction_comparison": get_correction_comparison,
    "prepare_result_file": prepare_result_file,
}


def execute_tool(name, arguments):
    """Execute only registered tools, with basic argument validation."""
    if name not in FUNCTIONS:
        return {"error": f"Unknown tool: {name}"}
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be an object."}

    schema = next(tool["parameters"] for tool in TOOLS if tool["name"] == name)
    allowed = schema["properties"]
    if any(key not in allowed for key in arguments):
        return {"error": "Unexpected tool argument."}
    if any(key not in arguments for key in schema["required"]):
        return {"error": "Required tool argument is missing."}

    for key, value in arguments.items():
        if not isinstance(value, str) or len(value) > 100:
            return {"error": f"Invalid {key}."}
        options = allowed[key].get("enum")
        if options and value not in options:
            return {"error": f"Invalid {key}."}
        if key == "case_id" and (not value.startswith("Case_") or not value[5:].isdigit()):
            return {"error": "Invalid case_id format."}

    try:
        return FUNCTIONS[name](**arguments)
    except (ValueError, TypeError, FileNotFoundError, KeyError) as error:
        return {"error": str(error)}
