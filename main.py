# main.py
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from bsde import DeepBSDE
import uvicorn
import asyncio
from concurrent.futures import ThreadPoolExecutor

app = FastAPI()

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.websocket("/ws/training")
async def websocket_training(ws: WebSocket):
    await ws.accept()

    config = await ws.receive_json()
    closed = False

    # Extract initial_price, ensuring it's a float or None
    initial_price = config.get("initial_price")
    if initial_price is not None:
        try:
            initial_price = float(initial_price)
        except (ValueError, TypeError):
            initial_price = None

    # Build model
    model = DeepBSDE(
        dim=config["dimension"],
        n_steps=config["n_steps"],
        T=config["maturity"],
        r=config["r"],
        sigma=config["sigma"],
        S0=config["S0"],
        strike=config["strike"],
        hidden_dim=config["hidden_dim"],
        depth=config["depth"],
        option_type=config["option_type"],
        initial_price=initial_price,  # float or None
        mode=config.get("mode", "trainable")  # Default to "trainable" if not provided
    )

    # Send initial price at iteration 0
    initial_price = float(model.Y0.detach().cpu().item())
    initial_stock = float(config["S0"])
    try:
        await ws.send_json({
            "iteration": 0,
            "loss": 0.0,
            "price": initial_price,
            "avg_stock": initial_stock
        })
    except:
        closed = True

    # Use a simple list to collect callbacks (thread-safe with GIL in Python)
    callback_data = []
    
    # Callback function that collects data from thread
    def callback(it, loss, price, avg_stock):
        if not closed:
            callback_data.append((it, loss, price, avg_stock))
    
    # Task to periodically send collected callbacks
    async def send_callbacks():
        nonlocal closed
        while not closed:
            if callback_data:
                # Copy and clear the list
                data_to_send = callback_data[:]
                callback_data.clear()
                
                # Send all collected updates
                for it, loss, price, avg_stock in data_to_send:
                    if not closed:
                        try:
                            await ws.send_json({
                                "iteration": it,
                                "loss": loss,
                                "price": price,
                                "avg_stock": avg_stock
                            })
                        except:
                            closed = True
                            break
            
            await asyncio.sleep(0.05)  # Check every 50ms
    
    # Start callback sender
    callback_task = asyncio.create_task(send_callbacks())

    # Run training in executor to avoid blocking
    loop = asyncio.get_event_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    
    try:
        final_price, final_stock = await loop.run_in_executor(
            executor,
            model.train_model,
            config["n_iterations"],
            config["batch_size"],
            config["learning_rate"],
            None,  # device
            config["option_type"],
            callback
        )
        # Wait for remaining callbacks to be sent
        await asyncio.sleep(0.5)
    finally:
        callback_task.cancel()
        try:
            await callback_task
        except asyncio.CancelledError:
            pass
        executor.shutdown(wait=False)

    # Send last message
    if not closed:
        await ws.send_json({"done": True, "final_price": final_price, "final_avg_stock": final_stock})

    try:
        await ws.close()
    except:
        pass


if __name__ == "__main__":
    uvicorn.run("main:app", reload=True)
