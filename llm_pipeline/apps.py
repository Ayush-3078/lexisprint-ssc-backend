from django.apps import AppConfig


class LlmPipelineConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "llm_pipeline"
    verbose_name = "LLM Staging Pipeline"
