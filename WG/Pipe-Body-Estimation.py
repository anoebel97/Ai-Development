"""
title: Combined Vision Analysis
description: Runs 3 vision models on an image, then combines results
"""

import copy
from pydantic import BaseModel, Field
from fastapi import Request
from open_webui.models.users import Users
from open_webui.utils.chat import generate_chat_completion


class Pipe:
    class Valves(BaseModel):
        MODEL_1_ID: str = Field(default="model_1_id_here")
        MODEL_2_ID: str = Field(default="model_2_id_here")
        MODEL_3_ID: str = Field(default="model_3_id_here")
        FINAL_MODEL_ID: str = Field(default="final_model_id_here")

    def __init__(self):
        self.valves = self.Valves()
        self.type = "pipe"
        self.name = "Combined Analysis"

    async def call_model(self, model_id, messages, request, user):
        body = {
            "model": model_id,
            "messages": messages,
            "stream": False,
        }
        response = await generate_chat_completion(request, body, user)
        return response["choices"][0]["message"]["content"]

    async def pipe(self, body: dict, __user__: dict, __request__: Request) -> str:
        user = await Users.get_user_by_id(__user__["id"])

        messages = body.get("messages", [])

        result_1 = await self.call_model(
            self.valves.MODEL_1_ID, copy.deepcopy(messages), __request__, user
        )
        result_2 = await self.call_model(
            self.valves.MODEL_2_ID, copy.deepcopy(messages), __request__, user
        )
        result_3 = await self.call_model(
            self.valves.MODEL_3_ID, copy.deepcopy(messages), __request__, user
        )

        # Build the final message: original image + original text + the 3 results
        last_user_msg = copy.deepcopy(messages[-1])

        summary_text = (
            f"\n\nAdditional analysis results for this image:\n"
            f"Model 1 result: {result_1}\n"
            f"Model 2 result: {result_2}\n"
            f"Model 3 result: {result_3}\n\n"
            "Using the image and the above results, give a combined answer to my request."
        )

        if isinstance(last_user_msg.get("content"), list):
            # content is a list of blocks (image_url, text, ...) — append a text block
            last_user_msg["content"].append({"type": "text", "text": summary_text})
        else:
            # content was plain string — just concatenate
            last_user_msg["content"] = last_user_msg.get("content", "") + summary_text

        final_messages = messages[:-1] + [last_user_msg]

        print(final_messages)
        final_response = await self.call_model(
            self.valves.FINAL_MODEL_ID,
            final_messages,
            __request__,
            user,
        )

        return final_response
