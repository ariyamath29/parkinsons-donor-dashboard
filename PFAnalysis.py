#!/usr/bin/env python
# coding: utf-8

# In[10]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[17]:


df = pd.read_csv("valid_donation_us.csv", dtype={"Zip Code": str})



# In[18]:


df.head()


# In[20]:


df.columns = (
    df.columns
    .str.lower()
    .str.strip()
    .str.replace(" ", "_")
)


# In[ ]:





# In[21]:


state_summary = df.groupby('state').agg(
    total_donations=('gift_amount', 'sum'),
    avg_donation=('gift_amount', 'mean'),
    num_donations=('gift_amount', 'count'),
    unique_donors=('constituent_id', 'nunique')
).sort_values(by='total_donations', ascending=False)

state_summary.head()
#States with most money, highest average gifts, and strongest donor base.


# In[29]:


zip_summary = df.groupby('zip_code').agg(
    total_donations=('gift_amount','sum'),
    avg_donation=('gift_amount','mean'),
    num_donations=('gift_amount','count'),
    unique_donors=('constituent_id','nunique')
).sort_values(by='total_donations', ascending=False)

zip_summary.head(5)



# In[30]:


df.groupby(['state','city']).agg(
    total_donations=('gift_amount','sum'),
    num_donations=('gift_amount','count')
).sort_values('total_donations', ascending=False).head(15)


# In[31]:


#time trend

df['gift_date'] = pd.to_datetime(df['gift_date'])

df['year'] = df['gift_date'].dt.year
df['month'] = df['gift_date'].dt.month
df['year_month'] = df['gift_date'].dt.to_period('M')

monthly_trend = df.groupby('year_month').agg(
    total_amount=('gift_amount','sum'),
    num_donations=('gift_amount','count')
).reset_index()

plt.figure()

plt.plot(monthly_trend['year_month'].astype(str),
         monthly_trend['total_amount'])

plt.xticks(rotation=90)
plt.title("Monthly Donation Trend")

plt.show()


# In[35]:


#Days with most donations

daily = df.groupby(df['gift_date'].dt.date).agg(
    total_amount=('gift_amount','sum'),
    num_donations=('gift_amount','count')
).reset_index()


# In[38]:


#Top days by donation count 
daily.sort_values('num_donations', ascending=False).head(10)

#EOY has many donations
#Late April & Early May
#October 2nd and 3rd


# In[39]:


#Top days by money raised
daily.sort_values('total_amount', ascending=False).head(10)


# In[40]:


donor_summary = df.groupby('constituent_id').agg(
    num_donations=('gift_amount','count'),
    total_given=('gift_amount','sum'),
    avg_gift=('gift_amount','mean')
)


# In[42]:


#repeat donor
donor_summary['repeat_donor'] = donor_summary['num_donations'] > 1

repeat_rate = donor_summary['repeat_donor'].mean()
repeat_rate

#27.73% donor repeat rate


# In[43]:


donor_summary.sort_values(by='total_given', ascending=False).head(10)


# In[44]:


plt.hist(df['gift_amount'], bins=50)

plt.title("Donation Distribution")

plt.show()


# In[45]:


#local fundraising hubs

city_summary = df.groupby(['state','city']).agg(
    total_amount=('gift_amount','sum'),
    num_donations=('gift_amount','count')
).sort_values('total_amount', ascending=False)

city_summary.head(15)


# In[48]:


#donor concentration

donor_summary = donor_summary.sort_values('total_given', ascending=False)

donor_summary['cumulative_revenue'] = donor_summary['total_given'].cumsum()

donor_summary['cum_percent'] = (
    donor_summary['cumulative_revenue'] /
    donor_summary['total_given'].sum()
)

donor_summary.head(100)


# In[ ]:




