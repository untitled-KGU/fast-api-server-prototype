from aio_pika import RobustConnection, connect_robust

from app.service.classifier import MaterialClassifier
from app.utils.storage import ImageStorage
from app.message.producer import ResultMessageProducer
from app.message.consumer import RequestMessageConsumer
from app.message.property import mq_property


async def init_rabbitmq(
    classifier: MaterialClassifier,
    storage: ImageStorage,
) -> RobustConnection | None:

    try:
        mq_connection = await connect_robust(mq_property.url)
        mq_channel = await mq_connection.channel()

        producer = ResultMessageProducer(mq_channel)
        consumer = RequestMessageConsumer(classifier, storage, producer)

        await consumer.start_consuming(mq_channel)

        print(f"[MQ] Connected to RabbitMQ ({mq_property.host}:{mq_property.port})")
        return mq_connection

    except Exception as e:
        print(f"[MQ] Failed to connect: {e}")
        return None

async def close_rabbitmq(connection: RobustConnection | None):
    if connection:
        await connection.close()
        print("[MQ] Connection closed.")