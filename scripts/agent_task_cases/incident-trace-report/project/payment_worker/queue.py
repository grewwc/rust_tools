"""At-least-once delivery semantics for the payment queue."""


class DeliveryQueue:
    def __init__(self, visibility_timeout_seconds):
        self.visibility_timeout_seconds = visibility_timeout_seconds
        self.messages = {}

    def receive(self, now):
        for message in self.messages.values():
            if message["acked"]:
                continue
            if message["visible_at"] <= now:
                message["delivery_count"] += 1
                message["visible_at"] = now + self.visibility_timeout_seconds
                return message
        return None

    def ack(self, delivery):
        self.messages[delivery["message_id"]]["acked"] = True

    def nack(self, delivery, now):
        self.messages[delivery["message_id"]]["visible_at"] = now
