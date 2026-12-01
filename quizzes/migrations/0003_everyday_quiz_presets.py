from django.db import migrations


def apply_everyday_presets(apps, schema_editor):
    QuizPreset = apps.get_model("quizzes", "QuizPreset")

    # Friendly default preset with zero negative marking
    QuizPreset.objects.update_or_create(
        code="everyday",
        defaults={
            "name": "Everyday Quick Check",
            "description": "10 relaxed questions (+1 correct, no negative marking).",
            "question_count": 10,
            "positive_mark": 1.0,
            "negative_mark": 0.0,
            "seconds_per_question": 45,
            "allowed_item_types": ["synonym", "antonym", "idiom", "ows"],
            "is_active": True,
        },
    )

    # Rename existing presets to everyday challenge labels while keeping code & mark rules intact
    updates = {
        "tier1": (
            "Standard Challenge",
            "Balanced timed challenge (+2 correct, -0.5 wrong, 0 skipped).",
        ),
        "tier2_p1": (
            "Strict Precision",
            "High-accuracy drill (+3 correct, -1 wrong, 0 skipped).",
        ),
        "tier2_p23": (
            "Classic Sprint",
            "Mixed 25-question sprint (+2 correct, -0.5 wrong, 0 skipped).",
        ),
    }
    for code, (name, description) in updates.items():
        QuizPreset.objects.filter(code=code).update(name=name, description=description)


def revert_everyday_presets(apps, schema_editor):
    QuizPreset = apps.get_model("quizzes", "QuizPreset")
    QuizPreset.objects.filter(code="everyday").delete()

    originals = {
        "tier1": (
            "Tier 1 English",
            "SSC CGL Tier 1 English format (+2 correct, -0.5 wrong, 0 unattempted).",
        ),
        "tier2_p1": (
            "Tier 2 Paper 1",
            "SSC CGL Tier 2 Paper 1 format (+3 correct, -1 wrong, 0 unattempted).",
        ),
        "tier2_p23": (
            "Tier 2 Paper 2/3 Style",
            "SSC CGL Tier 2 Paper 2/3 marking format (+2 correct, -0.5 wrong, 0 unattempted).",
        ),
    }
    for code, (name, description) in originals.items():
        QuizPreset.objects.filter(code=code).update(name=name, description=description)


class Migration(migrations.Migration):
    dependencies = [
        ("quizzes", "0002_seed_presets"),
    ]

    operations = [
        migrations.RunPython(apply_everyday_presets, revert_everyday_presets),
    ]
