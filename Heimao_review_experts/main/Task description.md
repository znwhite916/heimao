**Task:** Fine-grained Classification of “Pass” Complaints  (Brief Description)

**Background:** Existing API (Deepseek) labels complaints as “Pass/Fail” without specifying why. We need to re-examine all “Pass” cases and identify one of three failure reasons or confirm “Accepted.”

- **Failure Reasons:**
    1. Duplicate Submission
    2. Incorrect Merchant Name
    3. Platform Not Specified  

**Inputs:**
- Complaint text
- User‐provided merchant/platform name
- User ID, Order ID, Complaint status
- Evidence image(s) (screenshots, receipts, etc.)

**Outputs:**
- One of {“Accepted”, “Duplicate Submission”, “Incorrect Merchant Name”, “Platform Not Specified”}

**Approach:**
1. Either fuse with a tiny gate network or run experts in a fixed sequence (serial pipeline).
2. Optionally distill to a 7B model (LoRA+FP16) for 24 GB GPU deployment.

**Resources:**
- **Training:** 4 × A100-40 GB for 32 B (or 8 × A100-40 GB for 72 B), mixed-precision FP16.
- **Deployment:** Single 24 GB card (RTX 3090) running LoRA-FP16 model.
