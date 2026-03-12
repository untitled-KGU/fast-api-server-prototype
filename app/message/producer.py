import json
from aio_pika import Channel ,Message
from app.message.property import mq_property

class ResultMessageProducer:
    def __init__(self, channel: Channel):
        self.channel = channel
        self.exchange_name = mq_property.exchange_name
        self.routing_key = mq_property.result_routing_key

    async def publish_result(self, result_data: dict):
        if not self.exchange_name or not self.routing_key:
            print("[MQ] Exchange or Routing Key is not set.")
            return

        exchange = await self.channel.get_exchange(self.exchange_name)
        
        message = Message(
            body=json.dumps(result_data).encode('utf-8'),
            content_type="application/json"
        )
        
        await exchange.publish(message, routing_key=self.routing_key)
        print(f"[MQ] Sent result for request_id: {result_data.get('request_id')}")