import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export import SpanExporter

logger = logging.getLogger(__name__)

_CONFIGURED = False


class JsonLinesSpanExporter(SpanExporter):
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Iterable[ReadableSpan]) -> SpanExportResult:
        try:
            with self.path.open("a", encoding="utf-8") as output:
                for span in spans:
                    context = span.context
                    record = {
                        "name": span.name,
                        "trace_id": format(context.trace_id, "032x"),
                        "span_id": format(context.span_id, "016x"),
                        "parent_span_id": (
                            format(span.parent.span_id, "016x")
                            if span.parent else None
                        ),
                        "kind": str(span.kind),
                        "start_time_unix_nano": span.start_time,
                        "end_time_unix_nano": span.end_time,
                        "status": span.status.status_code.name,
                        "attributes": {
                            str(key): value for key, value in span.attributes.items()
                        },
                        "events": [
                            {
                                "name": event.name,
                                "attributes": {
                                    str(key): value
                                    for key, value in event.attributes.items()
                                },
                            }
                            for event in span.events
                        ],
                    }
                    output.write(json.dumps(record, ensure_ascii=False, default=str))
                    output.write("\n")
            return SpanExportResult.SUCCESS
        except Exception as exc:
            logger.exception("Could not write local OpenTelemetry spans: %s", exc)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def configure_telemetry(service_name: str) -> None:
    """Configure the application-wide OpenTelemetry tracer once."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    resource = Resource.create({
        "service.name": service_name,
        "service.version": os.getenv("OTEL_SERVICE_VERSION", "1.0.0"),
        "deployment.environment": os.getenv(
            "OTEL_DEPLOYMENT_ENVIRONMENT", "development"
        ),
    })

    provider = TracerProvider(resource=resource)
    trace.set_tracer_provider(provider)

    local_export = os.getenv("OTEL_LOCAL_EXPORT", "true").lower() in {
        "1", "true", "yes", "on"
    }
    if local_export:
        local_path = Path(os.getenv(
            "OTEL_LOCAL_EXPORT_PATH",
            "data/telemetry/spans.jsonl",
        ))
        if not local_path.is_absolute():
            project_root = Path(__file__).resolve().parent.parent
            local_path = project_root / local_path
        provider.add_span_processor(BatchSpanProcessor(
            JsonLinesSpanExporter(local_path)
        ))

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(
                        endpoint=endpoint,
                        insecure=os.getenv(
                            "OTEL_EXPORTER_OTLP_INSECURE", "true"
                        ).lower() == "true",
                    )
                )
            )
        except Exception as exc:
            logger.warning("OpenTelemetry OTLP exporter could not be configured: %s", exc)

    _CONFIGURED = True


def get_tracer(name: str = "app.agent"):
    configure_telemetry(os.getenv("OTEL_SERVICE_NAME", "agent-evaluation"))
    return trace.get_tracer(name)


def capture_content_enabled() -> bool:
    return os.getenv("OTEL_CAPTURE_CONTENT", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def attribute_json(value: Any) -> str:
    if not capture_content_enabled():
        return "[content capture disabled]"

    text = json.dumps(value, ensure_ascii=False, default=str)
    max_length = int(os.getenv("OTEL_MAX_ATTRIBUTE_LENGTH", "32768"))
    if len(text) <= max_length:
        return text
    return text[: max(0, max_length - 15)] + "...[truncated]"


def text_content(value: Any) -> str:
    if not capture_content_enabled():
        return "[content capture disabled]"
    if isinstance(value, str):
        text = value
    elif isinstance(value, list):
        text = "".join(
            block.get("text", "")
            for block in value
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    else:
        text = str(value)

    max_length = int(os.getenv("OTEL_MAX_ATTRIBUTE_LENGTH", "32768"))
    if len(text) <= max_length:
        return text
    return text[: max(0, max_length - 15)] + "...[truncated]"


def extract_plan(messages: Iterable[Any]) -> list[dict]:
    """Extract model-visible intermediate plans and tool decisions."""
    plan = []
    for message in messages:
        message_type = getattr(message, "type", "")
        if message_type != "ai":
            continue

        content = text_content(getattr(message, "content", ""))
        tool_calls = [
            {"name": call.get("name"), "args": call.get("args", {})}
            for call in (getattr(message, "tool_calls", []) or [])
        ]
        if content or tool_calls:
            plan.append({
                "step": len(plan) + 1,
                "content": content,
                "tool_calls": tool_calls,
            })
    return plan
