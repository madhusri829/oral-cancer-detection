
            # ---------------- PROBABILITY ANALYSIS ----------------

            st.divider()
            st.subheader("Probability Analysis")

            probability_values = {
                name: probability * 100
                for name, probability in zip(
                    result["classes"],
                    result["probabilities"]
                )
            }

            for name, probability in probability_values.items():
                st.write(f"**{name} Probability: {probability:.2f}%**")
                st.progress(float(probability / 100))

            highest_class = max(
                probability_values,
                key=probability_values.get
            )

            highest_probability = probability_values[highest_class]

            lowest_probability = min(probability_values.values())

            probability_difference = (
                highest_probability - lowest_probability
            )

            st.metric(
                "Highest Probability",
                f"{highest_probability:.2f}%",
                highest_class
            )

            st.metric(
                "Probability Difference",
                f"{probability_difference:.2f}%"
            )

            st.write("**Analysis Result**")

            st.info(
                f"The model assigned the highest score to "
                f"{highest_class} ({highest_probability:.2f}%)."
            )

            st.caption(
                "Softmax scores represent model outputs, not clinically "
                "validated disease probabilities or diagnostic certainty."
            )
