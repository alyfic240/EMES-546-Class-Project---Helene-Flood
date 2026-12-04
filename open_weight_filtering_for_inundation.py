"""
Classify Red Cross windshield observations using an open-weight instruction tuned language model

The script will:
1. Load a CSV file containing flood only windshield observations
2. Load an annotation protocol as a text file
3. Send each observation to the language model for classification
"""


#Import necessary libraries
import numpy as np
import pandas as pd
import time
from datetime import timedelta
from copy import deepcopy
import json
import sys
import os
from vllm import LLM, SamplingParams

#load the annotation protocol from a text file, modify the path 
with open("annotation_protocol.txt", "r") as f:
    ANNOTATION_PROTOCOL = f.read()


def _format_prompt(messages: list[dict]) -> str:
    """
    """
    tokenizer = llm.get_tokenizer() #Different models expect different prompt formats

    #Format the prompt for the model using the tokenizer's chat template
    prompt = tokenizer.apply_chat_template( 
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    return prompt


def build_prompt(observation: dict) -> list[dict]:
    """
    Build a prompt for the language model based on a windshield observation.
    """
    messages = [
        {
            "role": "system",
            "content": ANNOTATION_PROTOCOL,
        },
        {
            "role": "user",
            "content": f"""
Apply the annotation protocol to the following observation.

Observation:
{json.dumps(observation, indent=2)}

Return only valid JSON.
""",
        },
    ]

    return messages



def label_observations(observations: list[dict]) -> list[dict]:
    """
    Classify a list of windshield observations using a language model.
    """
    # Build and format a prompt string for each observation
    prompts = [
        _format_prompt(build_prompt(observation))
        for observation in observations
    ]

    # vLLM schedules all prompts together and returns results in input order
    outputs = llm.generate(prompts, sampling_params)

    # Extract the generated text string from each RequestOutput object
    return [out.outputs[0].text for out in outputs]


import json



def postprocess_output_text(result, observation, observation_id):
    """
    Parse one LLM response into dataframe columns.
    """
    row = {
        "observation_id": observation_id,
        "classification": observation["classification"],
        "narrative": observation["narrative"],
        "descriptions": observation["descriptions"],
        "parsing_error": False,
        "raw_model_output": result,
        "complete_loss": None,
        "flood_level_m": None,
        "rationale": "",
    }

    try:
        parsed = _extract_json(result)

        cl = parsed.get("complete_loss")
        row["complete_loss"] = 1 if str(cl).strip() == "1" else 0   # "" / None / 0 -> 0

        row["flood_level_m"] = _to_float_or_none(parsed.get("flood_level_m"))
        row["rationale"] = parsed.get("rationale", "")

        # Protocol rule: complete loss means no flood level
        if row["complete_loss"] == 1 and row["flood_level_m"] is not None:
            row["flood_level_m"] = None
            row["parsing_error"] = "rule_violation: flood_level with complete_loss"

    except Exception as e:
        row["parsing_error"] = f"{type(e).__name__}: {e}"

    return row


if __name__ == "__main__":

    pwd = os.getcwd() #This is the current working directory

    MODEL_ID = sys.argv[1] #The model ID is passed as a command line argument
    MODEL_NAME = MODEL_ID.split("/")[-1] #The model name is the last part of the model ID
    print(f"Using model: {MODEL_NAME}")

    #Load the windshield observations CSV file
    csv_path = sys.argv[2]

    windshield_data = pd.read_csv(csv_path)

    print(f"Loaded {len(windshield_data)} observations.")

    llm = LLM(
        model = MODEL_ID,
        dtype = "float16", #This is the data type for the model weights. Using fp16 can speed up inference and reduce memory usage, but may reduce accuracy
        max_model_len = 16000, #This is the maximum length of the model input. If the input is longer than this, it will be truncated. Can be set to diff values if needed.
        gpu_memory_utilization = 0.8, #This is the maximum GPU memory utilization. If the model uses more than this, it will be killed. Can be set to diff values if needed.
    )



    sampling_params = SamplingParams(
        #Temp for sampling. Lower values make the model more deterministic, higher values make it more random. 
        # 0.0 is deterministic, 1.0 is random.
        temperature = 0.0,

        #Maximum number of tokens to generate. Can be modified later.
        max_tokens = 2048,
    )

    observation_ids = windshield_data["objectid"].tolist() #Get the observation IDs from the CSV file

    observation_strings = windshield_data[
        ["classification", "narrative", "descriptions"]
    ].fillna("").to_dict(orient="records")

    results = label_observations(observation_strings) #This will hold the results of the classification
    result_df = pd.DataFrame([postprocess_output_text(result,observation_string,observation_id) for result,observation_string,observation_id in zip(results,observation_strings,observation_ids)])

    output_dir = os.path.join(pwd, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
    output_dir,
    f"Labeled_{MODEL_NAME}.csv"
    )

    result_df.to_csv(output_path, index=False)

    print(f"Results saved to: {output_path}", flush=True)
    print(result_df.head(), flush=True)