import httpx


class EdgarFilingSource:
    TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions"

    def __init__(self, user_agent: str):
        self.client = httpx.AsyncClient(
            headers={
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=60,
            follow_redirects=True,
        )
        self.companies = {}

    async def load_companies(self):
        response = await self.client.get(self.TICKERS_URL)
        response.raise_for_status()

        data = response.json()

        self.companies = {
            item["ticker"].upper(): {
                "cik": str(item["cik_str"]).zfill(10),
                "ticker": item["ticker"],
                "company_name": item["title"],
            }
            for item in data.values()
        }

        return self.companies

    def get_company(self, ticker: str):
        company = self.companies.get(ticker.upper())

        if company is None:
            raise ValueError(f"Company not found: {ticker}")

        return company

    async def get_filings(
        self,
        ticker: str,
        forms=("10-K", "10-Q"),
        limit=5,
    ):
        company = self.get_company(ticker)
        cik = company["cik"]

        response = await self.client.get(
            f"{self.SUBMISSIONS_URL}/CIK{cik}.json"
        )
        response.raise_for_status()

        data = response.json()
        recent = data["filings"]["recent"]

        filings = []

        for i, form in enumerate(recent["form"]):
            if form not in forms:
                continue

            accession = recent["accessionNumber"][i]
            document = recent["primaryDocument"][i]

            filing = {
                **company,
                "form": form,
                "filing_date": recent["filingDate"][i],
                "report_date": recent["reportDate"][i],
                "accession_number": accession,
                "primary_document": document,
                "url": (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{accession.replace('-', '')}/"
                    f"{document}"
                ),
            }

            filings.append(filing)

            if len(filings) >= limit:
                break

        return filings

    async def close(self):
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.close()
