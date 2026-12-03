import os
import subprocess
import sys

def start_mlflow_server():
    
    """
    Starts the MLflow tracking server.
    In a production environment, this would be handled by a
    dedicated process manager or Docker, but this script
    allows for easy local testing and CI smoke tests.
    """
    
    print("--- Initializing MLflow Tracking Server ---")

    # Docker Compose supplies these paths. Both point to /mlflow, a named
    # Docker volume, so experiment metadata and exported artifacts persist
    # when this container is recreated.
    backend_store_uri = os.getenv(
        "MLFLOW_BACKEND_STORE_URI", "sqlite:////mlflow/mlflow.db"
    )
    artifacts_destination = os.getenv(
        "MLFLOW_ARTIFACTS_DESTINATION", "file:///mlflow/artifacts"
    )
    host = os.getenv("MLFLOW_HOST", "0.0.0.0")
    port = os.getenv("MLFLOW_PORT", "5000")

    # Command to start the MLflow server
    # --host 0.0.0.0 makes it accessible from outside the container
    # --backend-store-uri defines where the experiment data is saved
    # --serve-artifacts makes the tracking server proxy artifact uploads,
    # allowing training code on the host or another container to use it.
    cmd = [
        "mlflow", "server",
        "--host", host,
        "--port", port,
        "--backend-store-uri", backend_store_uri,
        "--serve-artifacts",
        "--artifacts-destination", artifacts_destination,
        "--allowed-hosts",
        "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,mlflow-server,mlflow-server:5000",
    ]

    print(f"Executing: {' '.join(cmd)}")

    try:
        # Start the server as a subprocess
        # Do not capture the streams here: Docker collects stdout/stderr and
        # `docker compose logs mlflow-server` can then show MLflow's output.
        process = subprocess.Popen(cmd)
        print(f"MLflow server started successfully on port {port}...")
        return process
    except Exception as e:
        print(f"Failed to start MLflow server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    server_process = start_mlflow_server()
    # Keep the script running so the server stays alive
    try:
        server_process.wait()
    except KeyboardInterrupt:
        print("\nStopping MLflow server...")
        server_process.terminate()
