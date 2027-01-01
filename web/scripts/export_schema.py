"""Export the Pydantic schemas consumed by the dashboard."""

import json

from pydantic import TypeAdapter
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema

from castle_steward_engine.sdk.events import RunEvent
from castle_steward_engine.sdk.waits import WaitReply
from castle_steward_engine.serve import (
    AddDeviceRequest,
    DeleteDeviceResponse,
    DevicesResponse,
    DiscoverResponse,
    ErrorResponse,
    GroupsResponse,
    HealthResponse,
    JobEventsResponse,
    JobsResponse,
    LauncherResponse,
    OpenReviewRequest,
    ReplyRequest,
    StatsResponse,
    UnfinishedStatsResponse,
    WaitsResponse,
    WorkflowsResponse,
)
from castle_steward_engine.stats import StatsSummary
from castle_steward_engine.status import JobStatus


class WebSchema(GenerateJsonSchema):
    def field_title_should_be_set(self, schema: object) -> bool:
        # Keep field types inline instead of generating an alias for each field title.
        return False

    def tuple_schema(self, schema: core_schema.TupleSchema) -> JsonSchemaValue:
        result = super().tuple_schema(schema)
        # json-schema-to-typescript reads positional tuple schemas from `items`.
        if "prefixItems" in result:
            result["additionalItems"] = result.get("items", False)
            result["items"] = result.pop("prefixItems")
        return result

    def tagged_union_schema(self, schema: core_schema.TaggedUnionSchema) -> JsonSchemaValue:
        result = super().tagged_union_schema(schema)
        # A tagged union requires its discriminator even when a concrete model defaults it.
        if discriminator := result.get("discriminator"):
            tag = discriminator["propertyName"]
            for variant in result["oneOf"]:
                required = self.resolve_ref_schema(variant).setdefault("required", [])
                if tag not in required:
                    required.append(tag)
        return result


if __name__ == "__main__":
    responses = (
        DevicesResponse,
        DeleteDeviceResponse,
        DiscoverResponse,
        HealthResponse,
        JobsResponse,
        GroupsResponse,
        JobStatus,
        JobEventsResponse,
        WaitsResponse,
        StatsResponse,
        UnfinishedStatsResponse,
        StatsSummary,
        LauncherResponse,
        WorkflowsResponse,
        ErrorResponse,
    )
    requests = (AddDeviceRequest, OpenReviewRequest, ReplyRequest[WaitReply])
    roots, schema = TypeAdapter.json_schemas(
        [
            ("RunEvent", "serialization", TypeAdapter(RunEvent)),
            *((model.__name__, "serialization", TypeAdapter(model)) for model in responses),
            *((model.__name__, "validation", TypeAdapter(model)) for model in requests),
        ],
        schema_generator=WebSchema,
    )
    print(json.dumps({"anyOf": list(roots.values()), **schema}))
