"""Additional hand-written contrast cases, created after validation. Never fit on these."""

import json

from dataset import normalize
from fit import dataset
from task import LABELS

examples = {
    "Schedule": [
        "Block out next Friday for our radio interview.",
        "Apunta la cena del domingo en mi agenda.",
        "Rappelle-moi de sortir le gâteau à dix-huit heures.",
        "Bitte den Zahnarzttermin für Freitag eintragen.",
        "明日の会議を予定表に入れて。",
        "ذكّرني بإرسال الرسالة غدًا.",
    ],
    "Agenda": [
        "Am I free after the train arrives on Monday?",
        "¿A qué hora he quedado con Ana mañana?",
        "Est-ce que ma visite chez le dentiste figure dans mon planning ?",
        "Habe ich am Donnerstag noch Termine?",
        "今日の予定に面接は入っていますか。",
        "ما هي مواعيدي بعد الغداء؟",
    ],
    "Cancel": [
        "Take the radio interview off my calendar.",
        "Quita el recordatorio de llamar al taxi.",
        "Supprime le rendez-vous avec Alice de mon agenda.",
        "Streich bitte den Kochkurs aus meinem Kalender.",
        "金曜の打ち合わせをカレンダーから消して。",
        "احذف موعد طبيب الأسنان من تقويمي.",
    ],
    "Alarm": [
        "Wake me an hour before noon, just this once.",
        "Quiero que suene el despertador a las siete menos cuarto.",
        "Réveille-moi dans vingt minutes pour le train.",
        "Stell meinen Wecker morgen auf halb fünf.",
        "明日は五時半に起こしてください。",
        "أيقظني قبل شروق الشمس.",
    ],
    "Clock": [
        "Which day of the week will the 15th fall on?",
        "¿Ya es medianoche en Bogotá?",
        "Quelle heure est-il maintenant à Tunis ?",
        "Welches Datum haben wir übermorgen?",
        "大阪では今何時ですか。",
        "كم الساعة الآن في عمّان؟",
    ],
    "Mail": [
        "Did the airline send my receipt by email?",
        "Búscame el correo donde está la receta de mamá.",
        "Lis le dernier courriel de mon chauffeur.",
        "Zeig mir die ungelesenen E-Mails von Nora.",
        "昨日届いたメールを読んで。",
        "هل وصلتني رسالة إلكترونية من سلمى؟",
    ],
    "Send": [
        "Forward the email with my rail pass to Jo.",
        "Mándale a Leo por correo la lista de canciones.",
        "Réponds au courriel de Luc pour confirmer ma présence.",
        "Schreib Marie eine Mail mit der Wettervorhersage.",
        "田中さんにお礼のメールを送って。",
        "أرسل وصفة الكعكة إلى أمي بالبريد الإلكتروني.",
    ],
    "Music": [
        "Put on something by the band Radiohead.",
        "Pon mi lista de canciones para cocinar.",
        "Joue le dernier album de Stromae.",
        "Spiel ein Lied von den Beatles.",
        "静かなピアノ曲を流して。",
        "شغّل أغنية لأم كلثوم.",
    ],
    "Radio": [
        "Tune in to the local jazz station on FM.",
        "Sintoniza la emisora de deportes.",
        "Mets France Inter en direct.",
        "Schalte bitte den Sender Bayern 3 ein.",
        "地元のラジオ局に合わせて。",
        "شغّل إذاعة القاهرة الآن.",
    ],
    "News": [
        "Any new headlines about the rail strike?",
        "Dime los titulares económicos de hoy.",
        "Quelles sont les dernières nouvelles du Japon ?",
        "Was berichten die Nachrichten über die Wahl?",
        "今朝の国際ニュースを教えて。",
        "ما آخر أخبار الدوري الإسباني؟",
    ],
    "Events": [
        "Are there any free concerts around here this weekend?",
        "¿Qué exposiciones puedo visitar hoy en Madrid?",
        "Que peut-on faire en ville samedi soir ?",
        "Welche Stadtfeste finden im Juli hier statt?",
        "週末に近くでお祭りはありますか。",
        "هل هناك حفلات موسيقية قريبة الليلة؟",
    ],
    "Weather": [
        "Will I need a raincoat on my walk to the station?",
        "¿Va a helar en Toledo esta noche?",
        "Est-ce qu’il neigera sur Lyon lundi ?",
        "Wird es in Bonn heute noch sonnig?",
        "明日の朝は傘が必要ですか。",
        "ما توقعات الطقس في فاس يوم الجمعة؟",
    ],
    "Recipe": [
        "How can I make a custard without eggs?",
        "Explícame cómo preparar arroz con leche.",
        "Quels ingrédients faut-il pour une quiche ?",
        "Wie backe ich einen Apfelkuchen ohne Butter?",
        "おいしい味噌汁の作り方を教えて。",
        "كيف أحضّر شوربة العدس؟",
    ],
    "Route": [
        "When is the last train back from Cambridge?",
        "¿Cómo llego andando al teatro desde aquí?",
        "À quelle heure passe le prochain bus pour la gare ?",
        "Wie weit ist es von hier zum Bahnhof?",
        "空港行きの始発は何時ですか。",
        "كيف أصل إلى المتحف بالمترو؟",
    ],
    "Ticket": [
        "Reserve two seats on the night train to Edinburgh.",
        "Quiero comprar un billete de ida para Sevilla.",
        "Quel est le prix du billet de train pour Nice ?",
        "Buche eine Fahrkarte nach Wien für morgen.",
        "京都までの新幹線の切符を二枚買って。",
        "احجز لي تذكرة قطار إلى أسوان.",
    ],
    "Taxi": [
        "Get a cab to pick me up at the concert hall.",
        "Pídeme un taxi al aeropuerto para las seis.",
        "Envoie-moi un chauffeur à la gare.",
        "Bestell mir ein Taxi vor das Hotel.",
        "今すぐここにタクシーを呼んで。",
        "أريد سيارة أجرة إلى محطة القطار.",
    ],
}
assert list(examples) == LABELS
seen = {
    normalize(r["text"])
    for split in ("train", "dev", "test", "extra")
    for r in dataset(split)
}
with open("data/challenge.jsonl", "w") as f:
    for label, phrases in examples.items():
        for loc, text in zip(
            ["en-US", "es-ES", "fr-FR", "de-DE", "ja-JP", "ar-SA"], phrases, strict=True
        ):
            assert normalize(text) not in seen, text
            seen.add(normalize(text))
            print(
                json.dumps(
                    dict(
                        id="custom-" + label + "-" + loc,
                        locale=loc,
                        text=text,
                        gold=label,
                    ),
                    ensure_ascii=False,
                ),
                file=f,
            )
