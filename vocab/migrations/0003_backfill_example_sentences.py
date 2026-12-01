from django.db import migrations


def backfill_example_sentences(apps, schema_editor):
    VocabItem = apps.get_model("vocab", "VocabItem")
    to_update = []
    for item in VocabItem.objects.all().only("id", "example_sentence", "example_sentences"):
        sent = (item.example_sentence or "").strip()
        if sent and not item.example_sentences:
            item.example_sentences = [sent]
            to_update.append(item)
    if to_update:
        VocabItem.objects.bulk_update(to_update, ["example_sentences"])


def noop_reverse(apps, schema_editor):
    pass


class Migration(migrations.Migration):
    dependencies = [
        ("vocab", "0002_vocabitem_emoji_vocabitem_example_sentences_and_more"),
    ]

    operations = [
        migrations.RunPython(backfill_example_sentences, reverse_code=noop_reverse),
    ]
