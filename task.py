"""Single source of truth for the Switchboard routing protocol."""

MODEL = "Inkling-2-Mini-Switchboard"
# The output words are each one token in both vocabularies.
ROUTES = {
    "Schedule": ("calendar_set", "Create a calendar event or reminder"),
    "Agenda": ("calendar_query", "Check personal events, schedule or reminders"),
    "Cancel": ("calendar_remove", "Remove an event or reminder"),
    "Alarm": ("alarm_set", "Set a wake-up call or alarm"),
    "Clock": ("datetime_query", "Ask for the time, weekday or date"),
    "Mail": ("email_query", "Check, find or read email"),
    "Send": ("email_sendemail", "Write, send, forward or reply to email"),
    "Music": ("play_music", "Play a song, artist or playlist"),
    "Radio": ("play_radio", "Play a radio station"),
    "News": ("news_query", "Get news or headlines"),
    "Events": ("recommendation_events", "Discover public events or things to do"),
    "Weather": ("weather_query", "Check the weather or forecast"),
    "Recipe": ("cooking_recipe", "Find cooking instructions or recipes"),
    "Route": ("transport_query", "Directions, distance or transport timetables"),
    "Ticket": ("transport_ticket", "Find fares or book travel tickets"),
    "Taxi": ("transport_taxi", "Call a cab or arrange a rideshare"),
}
LABELS = list(ROUTES)
SEEN = ["en-US", "es-ES", "fr-FR", "de-DE", "ar-SA", "hi-IN", "ja-JP", "zh-CN"]
UNSEEN = ["sw-KE", "tr-TR", "ko-KR", "pt-PT"]


def prompt(text, detailed=False):
    if detailed:
        menu = "\n".join(f"{key} = {desc}" for key, (_, desc) in ROUTES.items())
        return (
            "Classify the multilingual voice request by its primary intent. "
            "Do not carry it out. Answer with just one exact label from this list.\n"
            + menu
            + "\nRequest: "
            + text
            + "\nLabel:"
        )
    return (
        "Classify the multilingual voice request. Output exactly one category from this list, without explanation.\n"
        + ", ".join(LABELS)
        + "\n\nRequest: "
        + text
    )


def request(text, model=MODEL, detailed=False):
    return dict(
        model=model,
        messages=[dict(role="user", content=prompt(text, detailed))],
        temperature=0,
        max_tokens=8,
        thinking_budget=0,
        stream=False,
        reasoning_effort="none",
        chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "none"},
    )
