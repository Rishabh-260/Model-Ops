import httpx
from prefect import get_client


def main():
    try:
        with get_client(sync_client=True) as client:
            for name in ("bootstrap", "monitor", "rollback"):
                client.read_deployment_by_name(f"{name}/local")
    except (httpx.HTTPError, RuntimeError):
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
