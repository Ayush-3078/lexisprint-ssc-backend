from django.db import migrations


def backfill_display_name(apps, schema_editor):
    User = apps.get_model("accounts", "User")
    to_update = []
    for user in User.objects.all().only("id", "name", "display_name"):
        clean_name = (user.name or "").strip()
        if clean_name and not (user.display_name or "").strip():
            user.display_name = clean_name
            to_update.append(user)
    if to_update:
        User.objects.bulk_update(to_update, ["display_name"])


def noop_reverse(apps, schema_editor):
    pass


class Migration(migrations.Migration):
    dependencies = [
        ("accounts", "0002_user_display_name_user_xp_total_and_more"),
    ]

    operations = [
        migrations.RunPython(backfill_display_name, reverse_code=noop_reverse),
    ]
