from django.db import migrations


def seed_presets(apps, schema_editor) -> None:
    QuizPreset = apps.get_model("quizzes", "QuizPreset")
    presets = [
        {
            "code": "tier1",
            "name": "Tier 1 English",
            "description": "SSC CGL Tier 1 English format (+2 correct, -0.5 wrong, 0 unattempted).",
            "question_count": 25,
            "positive_mark": 2.0,
            "negative_mark": 0.5,
            "seconds_per_question": 36,
            "allowed_item_types": ["synonym", "antonym", "idiom"],
            "is_active": True,
        },
        {
            "code": "tier2_p1",
            "name": "Tier 2 Paper 1",
            "description": "SSC CGL Tier 2 Paper 1 format (+3 correct, -1 wrong, 0 unattempted).",
            "question_count": 25,
            "positive_mark": 3.0,
            "negative_mark": 1.0,
            "seconds_per_question": 36,
            "allowed_item_types": ["synonym", "antonym", "idiom"],
            "is_active": True,
        },
        {
            "code": "tier2_p23",
            "name": "Tier 2 Paper 2/3 Style",
            "description": "SSC CGL Tier 2 Paper 2/3 marking format (+2 correct, -0.5 wrong, 0 unattempted).",
            "question_count": 25,
            "positive_mark": 2.0,
            "negative_mark": 0.5,
            "seconds_per_question": 36,
            "allowed_item_types": ["synonym", "antonym", "idiom"],
            "is_active": True,
        },
    ]
    for data in presets:
        code = data["code"]
        defaults = {k: v for k, v in data.items() if k != "code"}
        QuizPreset.objects.update_or_create(code=code, defaults=defaults)


def unseed_presets(apps, schema_editor) -> None:
    QuizPreset = apps.get_model("quizzes", "QuizPreset")
    QuizPreset.objects.filter(code__in=["tier1", "tier2_p1", "tier2_p23"]).delete()


class Migration(migrations.Migration):
    dependencies = [
        ("quizzes", "0001_initial"),
    ]

    operations = [
        migrations.RunPython(seed_presets, reverse_code=unseed_presets),
    ]
