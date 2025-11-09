from pydantic import BaseModel, Field
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from db import create_tables, SessionLocal, Invoice as InvoiceDB
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
import os
from dotenv import load_dotenv
from PIL import Image
from io import BytesIO

load_dotenv()

class Invoice(BaseModel):
    """Represents a single invoice with its extracted data."""
    invoice_number: str = Field(..., description="The unique identifier for the invoice.")
    invoice_date: str = Field(..., description="The date the invoice was issued.")
    vendor_name: str = Field(..., description="The name of the vendor or company that issued the invoice.")
    vendor_address: str = Field(..., description="The address of the vendor.")
    customer_name: str = Field(..., description="The name of the customer or company the invoice is for.")
    customer_address: str = Field(..., description="The address of the customer.")
    line_items: List[dict] = Field(..., description="A list of line items, each with a description, quantity, unit price, and total.")
    subtotal: float = Field(..., description="The subtotal of the invoice before taxes and discounts.")
    tax: float = Field(..., description="The total tax amount.")
    total: float = Field(..., description="The total amount of the invoice.")


class AgentState(TypedDict):
    """Represents the state of the agent, holding the invoice data and any intermediate results."""
    invoice: Invoice
    #TODO: Add more fields


def extract_invoice_data(state: AgentState):
    """
    Extracts invoice data from an image or URL.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        dict: The updated state with the extracted invoice data.
    """
    # TODO: Implement the logic to call the multimodal model and extract the invoice data.
    # For now, we'll just return a dummy invoice.
    invoice = Invoice(
        invoice_number="123",
        invoice_date="2022-01-01",
        vendor_name="Vendor",
        vendor_address="123 Vendor St",
        customer_name="Customer",
        customer_address="456 Customer St",
        line_items=[
            {"description": "Item 1", "quantity": 1, "unit_price": 10, "total": 10},
            {"description": "Item 2", "quantity": 2, "unit_price": 5, "total": 10},
        ],
        subtotal=20,
        tax=2,
        total=22,
    )
    return {"invoice": invoice}

@tool
def validate_invoice_data(invoice: Invoice) -> dict:
    """Validates the extracted invoice data."""
    subtotal = sum(item["total"] for item in invoice.line_items)
    if subtotal != invoice.subtotal:
        return {"error": "Subtotal does not match the sum of the line items."}
    tax = invoice.subtotal * 0.1  # Assuming a 10% tax rate for now
    if tax != invoice.tax:
        return {"error": "Tax does not match the expected tax."}
    total = invoice.subtotal + invoice.tax
    if total != invoice.total:
        return {"error": "Total does not match the sum of the subtotal and tax."}
    return {"status": "success"}

@tool
def verify_duplicate_invoice(invoice_number: str) -> bool:
    """Verifies if an invoice with the same number already exists in the database."""
    db = SessionLocal()
    try:
        existing_invoice = db.query(InvoiceDB).filter(InvoiceDB.invoice_number == invoice_number).first()
        return existing_invoice is not None
    finally:
        db.close()

@tool
def save_invoice_to_db(invoice: Invoice) -> dict:
    """Saves the validated invoice data to the database."""
    db = SessionLocal()
    try:
        db_invoice = InvoiceDB(**invoice.dict())
        db.add(db_invoice)
        db.commit()
        db.refresh(db_invoice)
        return {"status": "success"}
    finally:
        db.close()


def handle_error(state: AgentState):
    """
    Handles any errors that occur during the process.

    Args:
        state (AgentState): The current state of the agent.
    """
    error = state["error"]
    print(f"Error: {error}")
    return {}


tools = [validate_invoice_data, verify_duplicate_invoice, save_invoice_to_db]

# We need a model that can call tools
llm = ChatOpenAI(
    model="nvidia/nemotron-nano-12b-v2-vl:free",
    temperature=0,
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.getenv("OPENROUTER_API_KEY")
)

prompt = ChatPromptTemplate.from_template("""You are an invoice processing assistant.
Your task is to extract invoice data as structured JSON from images or URLs.
The JSON must conform to the following schema:
```json{
  "invoice_number": "string",
  "invoice_date": "string",
  "seller_name": "string",
  "seller_address": "string",
  "client_name": "string",
  "client_address": "string",
  "line_items": [
    {
    "description": "string",
    "quantity": number,
    "net_price": number,
    "net_worth": number,
    "VAT": number,
    "gross_worth": number
    }
  ],
  "subtotal": number,
  "tax": number,
  "total": number
}```
You have access to the following tools:
{tools}
Use the tools as needed to complete your task.
""")

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

workflow = StateGraph(AgentState)

img = BytesIO(agent.get_graph().draw_mermaid_png())
img = Image.open(img)
img.show()

if __name__ == "__main__":
    if not os.getenv("OPENROUTER_API_KEY") or not os.getenv("OPENROUTER_API_BASE"):
        raise ValueError("OPENAI_API_KEY and OPENAI_API_BASE environment variables must be set.")
    
    create_tables()
    
    image_path = "invoice.jpg"
